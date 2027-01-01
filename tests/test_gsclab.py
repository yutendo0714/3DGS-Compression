import json
import math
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


def test_xint_variant_runs_the_research_model_with_the_int_container():
    job = jobs.cosa_job("deep_blending", "playroom", 0.004, variant="xint", exp="E003", suffix="_obs")
    assert job.module == "gsclab.models.cosa_int"
    assert job.extra == []
    assert job.output.name == "xint_lmb0.004_obs"


def test_cosa_int_variant_defaults_match_the_official_config(monkeypatch, tmp_path):
    from gsclab.paths import COSA_ROOT, ensure_cosa_importable

    ensure_cosa_importable()
    monkeypatch.chdir(COSA_ROOT)  # COSA configs `# include` paths relative to its root
    from scaffold_codec_int.config import load_config as official_load
    from gsclab.models import cosa_int

    config, path = "config/codec30k_deep_blending.yaml", [f"data.model_path={tmp_path}"]
    (tmp_path / "observers.jsonl").write_text("{}\n")
    ours, official = cosa_int.load_config(config, path), official_load(config, path)
    assert ours.model.observer_log_every == 0 and ours.model.latent_context_rounding is False
    for key, value in vars(official.model).items():
        assert getattr(ours.model, key) == value, key
    assert vars(ours.train) == vars(official.train)
    assert (tmp_path / "observers.jsonl").exists()  # plain loading (e.g. for the ledger) keeps logs
    cosa_int.load_training_config(config, path)
    assert cosa_int.OUTPUT == tmp_path.resolve() and not (tmp_path / "observers.jsonl").exists()


def test_headroom_reads_pilot0_bounds_as_percent_of_total():
    from gsclab.analysis.pilot0_summary import headroom

    prototype = {"net_saving_pct_of_total_per_anchor_assignment": -1.0,
                 "block8_net_saving_pct_of_total": 0.5, "block16_net_saving_pct_of_total": 0.2}
    p = {"anchors": 1000, "ledger": {"total": 10000, "anchor_latent": 100},
         "orbit": {"tc_standardised_residual_bits_per_anchor": 8.0,
                   "high_rate_step_allocation_gain_bits_per_anchor": 4.0},
         "reco": {"prototypes": {"16": prototype, "64": {**prototype, "block16_net_saving_pct_of_total": 0.7}}},
         "set": {"label_information_pct_of_total": 1.5, "log2_k_factorial_pct_of_total": 2.0},
         "exploratory": {"spatial": {"scored_anchors": 5, "k1": {"net_saving_pct_of_total": 0.3}}}}
    h = headroom(p)
    assert h["orbit_rotation"] == pytest.approx(10.0) and h["orbit_steps"] == pytest.approx(5.0)
    assert h["reco"] == 0.7 and h["reco_where"] == "16³, M=64"
    assert h["set"] == pytest.approx(3.5) and h["spatial"] == 0.3 and h["latent_share"] == 1.0


def test_float_slope_is_positive_on_the_paper_curve():
    from gsclab.analysis.latent_collapse import float_slope

    assert 1.0 < float_slope("deep_blending", "playroom", 30.9) < 3.0


def test_paired_comparison_counts_no_gain_along_the_reference_curve_and_needs_every_point_for_the_noise_rule():
    from gsclab.analysis import two_seeds

    def curve(sizes, offset=0.0, k=0.8):  # PSNR = 30 + k ln(bytes / 1e6) + offset, in rate order (largest first)
        return [{"bytes": b, "PSNR": 30.0 + k * math.log(b / 1e6) + offset} for b in sizes]

    reference = curve((5e6, 2.5e6, 1e6))
    assert two_seeds.slopes(reference) == pytest.approx([0.8, 0.8, 0.8])
    # a test curve further along the same line (other sizes) gains nothing; one 0.1 dB above it gains 0.1 dB
    assert two_seeds.matched_differences(curve((4e6, 2.8e6, 0.9e6)), reference) == pytest.approx([0.0] * 3, abs=1e-12)
    assert two_seeds.matched_differences(curve((4e6, 2.8e6, 0.9e6), 0.1), reference) == pytest.approx([0.1] * 3)
    # a bent curve: the ends take the adjacent segment's slope, the middle the mean of both sides
    bent = [{"bytes": 4e6, "PSNR": 31.0}, {"bytes": 2e6, "PSNR": 30.0}, {"bytes": 1e6, "PSNR": 29.5}]
    s01, s12 = 1.0 / math.log(2.0), 0.5 / math.log(2.0)
    assert two_seeds.slopes(bent) == pytest.approx([s01, 0.5 * (s01 + s12), s12])

    s = two_seeds.summarise([1.0, 1.0, 1.0, -10.0])
    assert s["n"] == 4 and s["mean"] == pytest.approx(-1.75) and s["positive"] == 3
    assert s["drop_one_min"] == pytest.approx(-8.0 / 3.0)             # dropping a 1 leaves (1 + 1 - 10) / 3
    assert not two_seeds.noise_aware(s)
    steady = two_seeds.summarise([0.05, 0.06, 0.04, 0.05, 0.055, 0.045])
    assert two_seeds.noise_aware(steady) and steady["t"] > 2
    # one large point carries the mean: mean > 2 SE can hold while the rule still needs the mean without it > 0
    carried = {"mean": 0.1, "se": 0.04, "drop_one_min": -0.01}
    assert not two_seeds.noise_aware(carried) and not two_seeds.noise_aware(None)


def test_latent_context_rounding_feeds_the_decoder_value_and_keeps_the_noisy_rate(monkeypatch, tmp_path):
    import math

    import torch
    from gsclab.paths import COSA_ROOT, ensure_cosa_importable

    ensure_cosa_importable()
    monkeypatch.chdir(COSA_ROOT)
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale
    from scaffold_codec_int.qat import QATLinear
    from gsclab.models import cosa_int

    cfg = cosa_int.load_config("config/codec30k_deep_blending.yaml", [f"data.model_path={tmp_path}"]).model
    cfg.latent_context_rounding = True
    model = cosa_int.CompressedGaussianModel(cfg).train()
    for module in model.modules():  # plain float arithmetic: observers would change between calls
        if isinstance(module, QATLinear):
            for quantizer in (module.activation_fake_quant, module.weight_fake_quant):
                quantizer.disable_fake_quant()
                quantizer.disable_observer()
    n = 256
    model.anchor_latents = torch.nn.Parameter(torch.randn(n, cfg.anchor_latent_channels))
    with torch.no_grad():
        model.log_anchor_latent_coding_scale.fill_(math.log(0.7))
    context = torch.randn(n, cfg.anchor_context_channels).abs()
    captured = []
    monkeypatch.setattr(model, "fuse_anchor_latent", lambda c, latent: captured.append(latent) or c)

    torch.manual_seed(0)
    _, bits, distributions = model.quantize_anchor_latent(context)
    torch.manual_seed(0)
    noises = [torch.rand(n, 1) - 0.5 for _ in distributions]
    s = model.log_anchor_latent_coding_scale.exp() + 1e-8
    expected_bits = torch.zeros(n)
    for stage, ((mean, scale_index), noise) in enumerate(zip(distributions, noises)):
        latent = model.anchor_latents[:, stage:stage + 1]
        decoded = mean + torch.round((latent - mean) * s) / s
        assert torch.allclose(captured[0][:, stage:stage + 1], decoded, atol=1e-5)
        expected_bits -= gaussian_log_prob((latent - mean) * s + noise,
                                           indexed_gaussian_scale(scale_index))[:, 0] / math.log(2.0)
    assert torch.allclose(bits, expected_bits, rtol=1e-5, atol=1e-5)

    # straight-through: d(hat)/d(latent) = 1, d(hat)/d(log s) = -(round(z) - z)/s
    captured[0][:, 0].sum().backward()
    assert torch.allclose(model.anchor_latents.grad[:, 0], torch.ones(n))
    mean0 = distributions[0][0].detach()
    z = (model.anchor_latents[:, :1].detach() - mean0) * s.detach()
    expected = (-(torch.round(z) - z) / s.detach()).sum()
    assert torch.allclose(model.log_anchor_latent_coding_scale.grad, expected, rtol=1e-4)


def test_geometry_levels_takes_the_worst_logged_point_after_1k(tmp_path):
    from gsclab.analysis.latent_collapse import geometry_levels

    def record(iteration, geometry, stage1_step, fusion_step):
        return json.dumps({"iteration": iteration, "activation": {
            "anchor_latent_entropy.0.0": [-0.2, geometry, geometry / 254],
            "anchor_latent_entropy.1.0": [-1.0, 1.0, stage1_step],
            "anchor_latent_fusion.0": [-0.2, 1.0, fusion_step]}})

    (tmp_path / "observers.jsonl").write_text("\n".join([
        record(500, 1.0, 10.0, 10.0),      # before 1K: ignored
        record(1000, 3.0, 0.1, 0.2),       # 30 and 15 levels
        record(2000, 4.0, 0.5, 0.25)]) + "\n")  # 8 and 16 levels
    assert geometry_levels(tmp_path) == pytest.approx(8.0)
    assert geometry_levels(tmp_path / "missing") is None


def test_collapse_state_separates_final_transient_and_healthy_runs(tmp_path):
    from gsclab.analysis.baselines import collapse_state

    def run(name, latent_bytes, scales):
        d = tmp_path / name
        d.mkdir()
        (d / "ledger.json").write_text(json.dumps({"anchor_latent_0": latent_bytes, "feat": 1000 - latent_bytes,
                                                   "total": 1000}))
        (d / "metrics.jsonl").write_text("".join(
            json.dumps({"iteration": it, "anchor_latent_coding_scale": s}) + "\n" for it, s in scales.items()))
        return d

    assert collapse_state(run("final", 4, {5000: 1e-5, 30000: 0.02})) == "最終"
    assert collapse_state(run("transient", 60, {5000: 1e-4, 15000: 0.01, 15500: 0.06, 30000: 0.4})) == "一時：15.5Kで回復"
    assert collapse_state(run("healthy", 90, {2500: 0.24, 5000: 0.56, 30000: 0.83})) == "なし"


def test_metric_slopes_have_the_sign_of_better_quality_costing_more_bits():
    from gsclab.analysis.encode_steps import secant_slope
    from gsclab.analysis.latent_collapse import float_slope

    assert float_slope("deep_blending", "playroom", 0.9087, "ssim") > 0
    assert float_slope("deep_blending", "playroom", 0.2746, "lpips") < 0
    assert secant_slope("deep_blending", "playroom", 0.004, "psnr") > 0
    assert secant_slope("mipnerf360", "bicycle", 0.002, "lpips") < 0


def test_e004_stage2_applies_the_pre_registered_h3_outcomes(monkeypatch, tmp_path):
    from gsclab.analysis import latent_collapse as lc

    sizes = {"0.001": 3.0e6, "0.002": 2.2e6, "0.004": 1.5e6, "0.008": 0.95e6, "0.016": 0.6e6}
    psnrs = {"0.001": 31.2, "0.002": 31.1, "0.004": 30.9, "0.008": 30.6, "0.016": 30.2}

    def run(arm_scale, collapsed_scale):
        values = {}
        for scene in ("playroom", "drjohnson"):
            for lam in lc.STAGE2_LAMBDAS:
                collapsed = scene == "playroom" and lam == "0.004"
                official, mine = tmp_path / scene / f"o{lam}", tmp_path / scene / f"a{lam}"
                for d in (official, mine):
                    d.mkdir(parents=True, exist_ok=True)
                values[official] = {"psnr": psnrs[lam], "bytes": sizes[lam], "latent": 0 if collapsed else 1e5}
                scale = collapsed_scale if collapsed else arm_scale
                values[mine] = {"psnr": psnrs[lam], "bytes": sizes[lam] * scale, "latent": 1e5}
        monkeypatch.setattr(lc, "stage2_points", lambda arm, scene: {
            lam: (tmp_path / scene / f"o{lam}", tmp_path / scene / f"a{lam}") for lam in lc.STAGE2_LAMBDAS})
        monkeypatch.setattr(lc, "summary", lambda d: values[d])
        monkeypatch.setattr(lc, "paired_dpsnr", lambda a, b: (0.0, 0.01))
        monkeypatch.setattr(lc, "collapse_state", lambda d: "なし")
        monkeypatch.setattr(lc, "wandb_links", dict)
        monkeypatch.setattr(lc, "ROOT", tmp_path)
        return "\n".join(lc.stage2("F2"))

    assert "**一般的な改善**" in run(0.94, 0.94)
    assert "**崩壊時だけ効く頑健化**" in run(1.0, 0.85)
    worse = run(1.05, 1.05)
    assert "どちらの条件も満たさない" in worse and "悪化あり" in worse


def test_e004_stage3_applies_the_pre_registered_h3b_outcomes(monkeypatch, tmp_path):
    from gsclab.analysis import latent_collapse as lc

    sizes = dict(zip(lc.STAGE3_LAMBDAS, (6.0e6, 4.5e6, 3.2e6, 2.2e6, 1.4e6)))
    psnrs = dict(zip(lc.STAGE3_LAMBDAS, (25.6, 25.4, 25.1, 24.7, 24.2)))

    def run(scales):
        values = {}
        for scene in lc.STAGE3_SCENES:
            for lam in lc.STAGE3_LAMBDAS:
                official, mine = tmp_path / scene / f"o{lam}", tmp_path / scene / f"a{lam}"
                for d in (official, mine):
                    d.mkdir(parents=True, exist_ok=True)
                values[official] = {"psnr": psnrs[lam], "bytes": sizes[lam], "latent": 1e5}
                values[mine] = {"psnr": psnrs[lam], "bytes": sizes[lam] * scales[scene], "latent": 1e5}
        monkeypatch.setattr(lc, "arm_points", lambda arm, dataset, scene, lambdas: {
            lam: (tmp_path / scene / f"o{lam}", tmp_path / scene / f"a{lam}") for lam in lambdas})
        monkeypatch.setattr(lc, "summary", lambda d: values[d])
        monkeypatch.setattr(lc, "paired_dpsnr", lambda a, b: (0.0, 0.01))
        monkeypatch.setattr(lc, "collapse_state", lambda d: "なし")
        monkeypatch.setattr(lc, "wandb_links", dict)
        monkeypatch.setattr(lc, "ROOT", tmp_path)
        return "\n".join(lc.stage3("F2"))

    assert "**Mip-NeRF 360でも一般的な改善**" in run({"bicycle": 0.9, "garden": 0.95, "room": 0.97})
    assert "**改善は小さいが悪化しない**" in run({"bicycle": 0.97, "garden": 1.0, "room": 1.01})
    worse = run({"bicycle": 0.9, "garden": 0.93, "room": 1.03})
    assert "平均 > −5%" in worse and "悪化あり" in worse and "room" in worse


def test_rotated_coding_is_cosa_coding_in_the_identity_basis_and_inverts_with_fine_steps():
    import torch
    from gsclab.bitstream import ensure_cosa_importable
    from gsclab.probes import pilot0
    from gsclab.probes.orbit_rotation import rotated_coding

    ensure_cosa_importable()
    from scaffold_codec.entropy import indexed_gaussian_scale

    generator = torch.Generator(device="cuda").manual_seed(0)
    levels = torch.randint(10, 100, (500, 8), device="cuda", generator=generator).double()
    sigma = indexed_gaussian_scale(levels.float()).double()
    residual = torch.randn(500, 8, device="cuda", dtype=torch.float64, generator=generator) * sigma
    identity = torch.eye(8, dtype=torch.float64, device="cuda")
    bits, reconstructed = rotated_coding(residual, sigma, identity, torch.ones(8, dtype=torch.float64, device="cuda"))
    assert torch.equal(reconstructed, residual.round())
    assert torch.allclose(bits, pilot0.model_bits(residual.round(), levels))
    q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64, device="cuda", generator=generator))
    _, fine = rotated_coding(residual, sigma, q, torch.full((8,), 1e-4, dtype=torch.float64, device="cuda"))
    assert torch.allclose(fine, residual, atol=1e-3)


def test_intra_anchor_inputs_only_use_offsets_decoded_before_the_slot():
    import torch
    from gsclab.probes.set_offsets import intra_anchor_inputs

    mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.bool, device="cuda")
    values = torch.arange(18, dtype=torch.float32, device="cuda").reshape(2, 3, 3) + 1
    z = torch.full((4, 3), 7.0, device="cuda")
    position = torch.zeros(2, 3, device="cuda")
    inputs, anchor, has_earlier = intra_anchor_inputs(mask, values * mask[:, :, None], z, position)
    assert anchor.tolist() == [0, 0, 1, 1] and has_earlier.tolist() == [False, True, False, True]
    previous_values = inputs[:, :9].reshape(4, 3, 3)
    assert torch.equal(previous_values[1, 0], values[0, 0]) and previous_values[1, 1:].abs().sum() == 0
    assert torch.equal(previous_values[3, 1], values[1, 1]) and previous_values[3, 2].abs().sum() == 0
    assert previous_values[[0, 2]].abs().sum() == 0 and inputs[[0, 2], 9:18].abs().sum() == 0


def test_prototype_oracle_pays_for_indices_and_finds_clustered_residuals():
    import torch
    from gsclab.bitstream import ensure_cosa_importable
    from gsclab.probes.reco_attributes import prototype_oracle

    ensure_cosa_importable()
    generator = torch.Generator(device="cuda").manual_seed(0)
    n = 4000
    levels = torch.full((n, 3), 60.0, device="cuda")       # sigma of a few steps
    coords = torch.randint(0, 64, (n, 3), device="cuda", generator=generator)
    owner = torch.arange(n, device="cuda")
    noise = torch.randn(n, 3, device="cuda", generator=generator)
    centres = torch.tensor([[-12.0, 0, 0], [12.0, 0, 0]], device="cuda")
    clustered = centres[torch.randint(0, 2, (n,), device="cuda", generator=generator)] + noise
    total = 1e6
    gain = prototype_oracle(clustered, levels, owner, coords, total)["16"]["per_element"]
    none = prototype_oracle(noise, levels, owner, coords, total)["16"]["per_element"]
    assert gain > 0 and none < 0


def test_adaptive_basis_is_cosa_coding_when_the_sensitivity_is_isotropic_and_inverts_with_fine_steps():
    import torch
    from gsclab.bitstream import ensure_cosa_importable
    from gsclab.probes import pilot0
    from gsclab.probes.orbit_adaptive import adaptive_coding, whitening

    ensure_cosa_importable()
    generator = torch.Generator(device="cuda").manual_seed(0)
    sigma = torch.rand(300, 6, device="cuda", dtype=torch.float64, generator=generator) * 4 + 0.5   # distinct per channel
    residual = torch.randn(300, 6, device="cuda", dtype=torch.float64, generator=generator) * sigma
    w, w_inv = whitening(torch.eye(6, dtype=torch.float64, device="cuda") * 3.0, 1.0)
    bits, reconstructed = adaptive_coding(residual, sigma, w, w_inv, 1.0)
    assert torch.allclose(reconstructed, residual.round())
    assert float(bits.sum()) == pytest.approx(float(pilot0.model_bits(residual.round(), pilot0.nearest_level(sigma)).sum()), rel=1e-6)
    a = torch.randn(6, 6, dtype=torch.float64, device="cuda", generator=generator)
    w, w_inv = whitening(a @ a.T + 0.5 * torch.eye(6, dtype=torch.float64, device="cuda"), 1.0)
    assert torch.allclose(w @ w_inv, torch.eye(6, dtype=torch.float64, device="cuda"), atol=1e-9)
    assert abs(float(torch.linalg.det(w)) - 1.0) < 1e-9
    _, fine = adaptive_coding(residual, sigma, w, w_inv, 1e-5)
    assert torch.allclose(fine, residual, atol=1e-3)


def test_e009_stage_b_verdict_is_taken_on_the_first_qualifying_runs(tmp_path):
    import os
    from gsclab.analysis.orbit_rotation import stage_b_lines

    def report(i, dataset, psnr, ssim=-1.0, lpips=-1.0):
        path = tmp_path / f"r{i}.json"
        path.write_text("{}")
        os.utime(path, (1000 + i, 1000 + i))
        return f"E004/{dataset}/s{i}/run", {"run": f"E004/{dataset}/s{i}/run", "path": path,
                                            "arms": {"adaptive_g0.5": {"bd_rate_pct": {"PSNR": psnr, "SSIM": ssim, "LPIPS": lpips}}}}

    runs = dict(report(i, "deep_blending", -2.0) for i in range(5))
    assert "そろってから" in "\n".join(stage_b_lines(runs))
    runs.update([report(5, "deep_blending", -2.0)])
    assert "そろってから" in "\n".join(stage_b_lines(runs))          # six runs but no Mip-NeRF 360 yet
    runs.update([report(6, "mipnerf360", +3.0, ssim=+1.0)])
    text = "\n".join(stage_b_lines(runs))
    assert "7本で判定" in text and "**成立**" in text               # 6/7 runs all <= 0, mean PSNR -1.29%
    runs.update([report(i, "mipnerf360", +5.0) for i in range(7, 10)])
    assert "**成立**" in "\n".join(stage_b_lines(runs)) and "判定後の追加run" in "\n".join(stage_b_lines(runs))


def test_orbit_fold_keeps_the_coded_symbols_and_the_render_mlp_outputs():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models.cosa_orbit import RENDER_MLPS, CompressedGaussianModel, ModelConfig

    torch.manual_seed(0)
    model = CompressedGaussianModel(ModelConfig(orbit_rotation=True, orbit_channel_steps=True)).double()
    c = model.cfg.anchor_feat_channels
    with torch.no_grad():
        model.anchor_feat = torch.nn.Parameter(torch.randn(200, c, dtype=torch.double))
        model.orbit_generator.normal_(0, 0.3)
        model.orbit_log_channel_scale.normal_(0, 0.5)
        for p in model.feat_context_entropy.parameters():
            p.normal_(0, 0.3)
        context = torch.randn(200, model.cfg.anchor_context_channels, dtype=torch.double)
        extra = {name: torch.randn(200, getattr(model, name)[0].in_features - c, dtype=torch.double) for name in RENDER_MLPS}

        q, s = model.orbit_q(), model.feat_coding_scales()
        assert torch.allclose(q @ q.T, torch.eye(c, dtype=torch.double), atol=1e-10)
        mean = model.feat_context_entropy(context)[:, :c]
        symbols = ((model.anchor_feat @ q.T - mean) * s).round()
        decoded = (mean + symbols / s) @ q
        before = {name: getattr(model, name)(torch.cat((decoded, extra[name]), 1)) for name in RENDER_MLPS}

        model.fold_gauge()
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        assert torch.allclose(model.feat_coding_scales(), s0.expand(c))
        folded_mean = model.feat_context_entropy(context)[:, :c]
        folded_symbols = ((model.anchor_feat - folded_mean) * s0).round()
        assert torch.equal(folded_symbols, symbols)
        folded_decoded = folded_mean + folded_symbols / s0
        for name in RENDER_MLPS:
            after = getattr(model, name)(torch.cat((folded_decoded, extra[name]), 1))
            assert torch.allclose(after, before[name], atol=1e-9)


def test_orbit_klt_basis_decorrelates_and_folds_like_the_learned_rotation():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.analysis import decode_check
    from gsclab.models.cosa_orbit import RENDER_MLPS
    from gsclab.models.cosa_orbit_klt import CompressedGaussianModel, ModelConfig, klt_basis

    torch.manual_seed(0)
    model = CompressedGaussianModel(ModelConfig(orbit_klt=True, orbit_channel_steps=True)).double()
    c = model.cfg.anchor_feat_channels
    mix = torch.randn(c, c, dtype=torch.double)
    with torch.no_grad():
        model.anchor_feat = torch.nn.Parameter(torch.randn(500, c, dtype=torch.double) @ mix)
        model.orbit_klt_basis.copy_(klt_basis(model.anchor_feat).double())
        model.orbit_log_channel_scale.normal_(0, 0.5)
        for p in model.feat_context_entropy.parameters():
            p.normal_(0, 0.3)
    b = model.orbit_klt_basis
    assert torch.allclose(b @ b.T, torch.eye(c, dtype=torch.double), atol=1e-5)
    y = (model.anchor_feat - model.anchor_feat.mean(0)) @ b.T
    cov = y.T @ y / (len(y) - 1)
    assert (cov - torch.diag(torch.diag(cov))).abs().max() < 1e-3 * cov.diag().max()
    assert (cov.diag()[:-1] >= cov.diag()[1:] - 1e-6).all()
    assert torch.allclose(model.orbit_q(), b)                    # A stays 0: the rotation is the KLT
    assert not model.orbit_generator.requires_grad

    with torch.no_grad():
        context = torch.randn(500, model.cfg.anchor_context_channels, dtype=torch.double)
        extra = {name: torch.randn(500, getattr(model, name)[0].in_features - c, dtype=torch.double) for name in RENDER_MLPS}
        s = model.feat_coding_scales()
        mean = model.feat_context_entropy(context)[:, :c]
        symbols = ((model.anchor_feat @ b.T - mean) * s).round()
        before = {name: getattr(model, name)(torch.cat(((mean + symbols / s) @ b, extra[name]), 1)) for name in RENDER_MLPS}
        state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
        model.fold_gauge()
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        folded_mean = model.feat_context_entropy(context)[:, :c]
        assert torch.equal(((model.anchor_feat - folded_mean) * s0).round(), symbols)
        decoded = folded_mean + symbols / s0
        for name in RENDER_MLPS:
            assert torch.allclose(getattr(model, name)(torch.cat((decoded, extra[name]), 1)), before[name], atol=1e-8)
        # decode_check folds the trained features of a KLT run the same way
        assert torch.allclose(decode_check.folded_features(state), model.anchor_feat.double(), atol=1e-3)


def test_orbit_switches_off_is_the_official_float_model():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models.cosa_orbit import CompressedGaussianModel, ModelConfig

    model = CompressedGaussianModel(ModelConfig())
    assert not model.orbit_active
    assert [n for n, _ in model.coded_model_parameters()] == [n for n, _ in Official(ModelConfig()).coded_model_parameters()]


def test_e012_rule_uses_seed_means_and_the_bootstrap(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import orbit_replicates as orr

    sizes = dict(zip(orr.LAMBDAS, (3.0e6, 1.35e6, 0.55e6)))
    psnrs = dict(zip(orr.LAMBDAS, (31.2, 30.9, 30.2)))

    def fake(scale, shift, jitter):
        data = {}
        for arm in ("O0", "O3"):
            for lam in orr.LAMBDAS:
                runs = []
                for seed in orr.SEEDS:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{scale}_{shift}"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps({"anchor_latent": 1, "feat": 1, "total": 10}))
                    s, p = (scale, shift) if arm == "O3" else (1.0, 0.0)
                    runs.append({"dir": d, "bytes": sizes[lam] * s * (1 + jitter * (seed - 1)), "PSNR": psnrs[lam] + p,
                                 "SSIM": psnrs[lam] / 34 + p / 100, "LPIPS": 1 - psnrs[lam] / 34 - p / 100})
                data[(arm, lam)] = runs
        monkeypatch.setattr(orr, "cells", lambda: data)
        return orr.table()

    assert "**Orbit-TをG3へ**" in fake(0.9, 0.02, 0.003)
    assert "**Orbit-T（全anchor共通のゲージの学習）はno-go**" in fake(1.0, 0.0, 0.003)


def test_e013_rules_need_two_scenes_and_the_rotation_margin(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import orbit_g3 as g3

    def fake(scale_of):   # scale_of[arm][scene] = size factor (quality equal)
        def cells(dataset, scene):
            lambdas = g3.SCENES[(dataset, scene)]
            base = dict(zip(lambdas, (3.0e6, 1.4e6, 0.6e6)))
            psnr = dict(zip(lambdas, (31.0, 30.5, 29.8)))
            out = {}
            for arm in g3.ARMS:
                for lam in lambdas:
                    runs = []
                    for seed in g3.SEEDS:
                        d = tmp_path / f"{scene}_{arm}_{lam}_{seed}_{id(scale_of)}"
                        d.mkdir(parents=True, exist_ok=True)
                        (d / "ledger.json").write_text(json.dumps({"anchor_latent": 1, "feat": 1, "total": 10}))
                        runs.append({"dir": d, "bytes": base[lam] * scale_of[arm][scene] * (1 + 0.002 * seed),
                                     "PSNR": psnr[lam], "SSIM": psnr[lam] / 34, "LPIPS": 1 - psnr[lam] / 34})
                    out[(arm, lam)] = runs
            return out
        monkeypatch.setattr(g3, "cells", cells)
        return g3.table()

    ones = {"drjohnson": 1.0, "room": 1.0, "garden": 1.0}
    both = fake({"O0": ones, "O1": {"drjohnson": 0.97, "room": 0.97, "garden": 0.97}, "O3": {"drjohnson": 0.9, "room": 0.92, "garden": 1.0}})
    assert "回転を含む）は一般性あり" in both
    steps_only = fake({"O0": ones, "O1": {"drjohnson": 0.9, "room": 0.9, "garden": 0.9}, "O3": {"drjohnson": 0.9, "room": 0.9, "garden": 0.9}})
    assert "回転そのものの寄与は示せない" in steps_only
    one_scene = fake({"O0": ones, "O1": ones, "O3": {"drjohnson": 0.9, "room": 1.0, "garden": 1.0}})
    assert "playroomに限った改善" in one_scene


def _set_model_with_random_state(n=64):
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models.cosa_set import CompressedGaussianModel, ModelConfig

    torch.manual_seed(0)
    model = CompressedGaussianModel(ModelConfig(set_renderer=True, set_canonical_order=True)).cuda().eval()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    model.set_anchor(torch.randn(n, 3, device="cuda"))
    model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda"))
    model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda"))
    model.offset_mask_logits = torch.nn.Parameter(torch.randn(n, k, device="cuda"))
    model.hard_offset_mask = torch.rand(n, k, device="cuda") > 0.6
    model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.1 - 3)
    model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.1 - 3)
    with torch.no_grad():
        model.mlp_set_gaussian[-1].bias[0] = 2.0     # most Gaussians selected (opacity > 0)
    return model


def _gaussian_set(model):
    import torch
    from types import SimpleNamespace
    from gsclab.models.cosa_set import generate_neural_gaussians

    camera = SimpleNamespace(camera_center=torch.tensor([5.0, 1.0, 2.0], device="cuda"))
    with torch.no_grad():
        out = torch.cat(generate_neural_gaussians(camera, model), 1)
    return out[torch.argsort(out[:, 0])]


def test_set_renderer_is_slot_permutation_invariant_and_canonical_order_keeps_the_render():
    import torch

    model = _set_model_with_random_state()
    before = _gaussian_set(model)
    assert before.shape[0] > 10
    perm = torch.argsort(torch.rand(model.offset.shape[:2], device="cuda"), dim=1)
    with torch.no_grad():
        model.offset.data = torch.gather(model.offset.data, 1, perm[:, :, None].expand_as(model.offset))
        model.hard_offset_mask = torch.gather(model.hard_offset_mask, 1, perm)
    assert torch.allclose(_gaussian_set(model), before, atol=1e-5)
    model.canonicalize_slots()
    mask = model.hard_offset_mask
    counts = mask.sum(1)
    assert torch.equal(mask, torch.arange(mask.shape[1], device="cuda")[None, :] < counts[:, None])   # first K slots
    assert torch.allclose(_gaussian_set(model), before, atol=1e-5)


def test_set_activation_checkpoint_gives_the_same_outputs_and_gradients():
    import torch
    from torch.utils.checkpoint import checkpoint
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models.cosa_set import CompressedGaussianModel, ModelConfig, slot_free_outputs

    torch.manual_seed(0)
    model = CompressedGaussianModel(ModelConfig(set_renderer=True)).cuda()
    n, k, c = 300, model.cfg.n_offsets, model.cfg.anchor_feat_channels
    fvd = torch.randn(n, c + 4, device="cuda", requires_grad=True)
    offsets = torch.randn(n, k, 3, device="cuda", requires_grad=True)
    weights = [torch.randn(n * k, d, device="cuda") for d in (1, 3, 7)]

    def grads(outputs):
        loss = sum((o * w).sum() for o, w in zip(outputs, weights))
        params = [fvd, offsets, *model.set_parameters()]
        return [o.detach() for o in outputs], torch.autograd.grad(loss, params)

    plain = grads(slot_free_outputs(model, fvd, offsets))
    stored = grads(checkpoint(slot_free_outputs, model, fvd, offsets, use_reentrant=False))
    for a, b in zip(plain[0] + list(plain[1]), stored[0] + list(stored[1])):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)


def test_set_switches_off_is_the_official_float_model():
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models.cosa_set import CompressedGaussianModel, ModelConfig

    names = [n for n, _ in CompressedGaussianModel(ModelConfig()).coded_model_parameters()]
    assert names == [n for n, _ in Official(ModelConfig()).coded_model_parameters()]
    slot_free = [n for n, _ in CompressedGaussianModel(ModelConfig(set_renderer=True)).coded_model_parameters()]
    assert not any(n.startswith(("mlp_opacity.", "mlp_cov.", "mlp_color.")) for n in slot_free)
    assert any(n.startswith("mlp_set_") for n in slot_free)


def test_scaffold_set_uniform_init_spreads_initial_and_grown_anchors_and_zeros_is_official(monkeypatch):
    import numpy as np
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold.config import TrainConfig
    from utils.graphics_utils import BasicPointCloud
    from gsclab.models import scaffold_set

    points = np.random.default_rng(0).uniform(-1, 1, (300, 3))
    pcd = BasicPointCloud(points=points, colors=np.zeros_like(points), normals=np.zeros_like(points))
    k, c, grown = 4, 8, 5
    new = lambda: {"anchor": torch.zeros(grown, 3, device="cuda"), "offset": torch.zeros(grown, k, 3, device="cuda"),
                   "anchor_feat": torch.zeros(grown, c, device="cuda"), "opacity": torch.zeros(grown, 1, device="cuda"),
                   "scaling": torch.zeros(grown, 6, device="cuda"), "rotation": torch.zeros(grown, 4, device="cuda")}
    offsets = {}
    for mode in scaffold_set.OFFSET_INITS:
        monkeypatch.setattr(scaffold_set, "OFFSET_INIT", mode)
        torch.manual_seed(0)
        model = scaffold_set.SetGaussianModel(c, k, 0.05, 0.05, appearance_dim=0)   # as config/scaffold15k_*.yaml
        model.create_from_pcd(pcd, 1.0)
        model.training_setup(TrainConfig())
        initial = model._offset.detach().clone()
        out = model.cat_tensors_to_optimizer(new())                  # what anchor growing hands over
        assert torch.equal(out["offset"][:-grown], initial) and torch.equal(out["anchor"][-grown:], new()["anchor"])
        offsets[mode] = (initial, out["offset"][-grown:].detach())
    for part in offsets["zeros"]:                                    # official: all offsets start at 0
        assert torch.equal(part, torch.zeros_like(part))
    for part in offsets["uniform"]:                                  # E015: U[-1/2, 1/2]^3, slots distinct
        assert part.abs().max() <= 0.5 and part.std() > 0.2
        gaps = (part[:, :, None] - part[:, None]).norm(dim=-1) + 1e9 * torch.eye(k, device="cuda")
        assert gaps.min() > 0
    with pytest.raises(ValueError):
        scaffold_set.initial_offsets(torch.zeros(1, k, 3), "ones")


def test_scaffold_set_main_strips_its_options_before_scaffold_parses_the_dotlist(monkeypatch):
    import sys
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import scaffold_set

    seen = {}
    monkeypatch.setattr(scaffold_set, "OFFSET_INIT", "zeros")
    monkeypatch.setattr(scaffold_set.scaffold_train, "main", lambda: seen.setdefault("argv", list(sys.argv[1:])) and 0)
    monkeypatch.setattr(sys, "argv", ["scaffold_set"])
    scaffold_set.main(["cfg.yaml", "data.scene=playroom", "set.offset_init=uniform"])
    assert seen["argv"] == ["cfg.yaml", "data.scene=playroom"] and scaffold_set.OFFSET_INIT == "uniform"
    with pytest.raises(ValueError):
        scaffold_set.main(["cfg.yaml", "set.offset_init=gauss"])
    with pytest.raises(ValueError):
        scaffold_set.main(["cfg.yaml", "set.width=128"])


def test_e015_gate_and_h15_follow_the_pre_registered_rules(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import set_init as si

    monkeypatch.setattr(si, "SCAFFOLD", tmp_path / "scaffold")
    assert si.gate() is None and si.main(["--gate"]) == 2
    (tmp_path / "scaffold").mkdir()
    for psnr, expected in ((30.95, True), (30.94, False)):
        (tmp_path / "scaffold" / "results.json").write_text(
            json.dumps({"ours_15000": {"PSNR": psnr, "SSIM": 0.91, "LPIPS": 0.26, "anchors": 200_000}}))
        assert si.gate() is expected and si.main(["--gate"]) == (0 if expected else 1)

    sizes = dict(zip(si.LAMBDAS, (3.0e6, 1.35e6, 0.55e6)))
    psnrs = dict(zip(si.LAMBDAS, (31.2, 30.9, 30.2)))

    def fake(s2u_scale, with_s1u=True):
        data = {}
        for arm, seeds in si.SEEDS.items():
            scale = s2u_scale if arm == "S2u" else 1.0
            for lam in si.LAMBDAS:
                runs = []
                for seed in seeds:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{s2u_scale}"
                    d.mkdir(exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps({"offset_mask": 10, "offset_mask_cdf": 1, "offset": 50, "total": 200}))
                    present = with_s1u or arm != "S1u"
                    runs.append({"dir": d, "bytes": sizes[lam] * scale * (1 + 0.002 * seed), "anchors": 100, "PSNR": psnrs[lam],
                                 "SSIM": psnrs[lam] / 34, "LPIPS": 1 - psnrs[lam] / 34} if present else None)
                data[(arm, lam)] = runs
        monkeypatch.setattr(si, "cells", lambda: data)
        monkeypatch.setattr(si, "gate", lambda: True)
        return si.table()

    early = fake(0.9, with_s1u=False)            # H15 needs only S2u and O0
    assert "H15（S2u vs O0" in early and "：成立" in early and "**Set-T（uniform初期化）をG3へ**" in early
    assert "分解（記述）：12 runとE014のS1・S2が揃ってから" in early
    full = fake(1.03)
    assert "不成立" in full and "**この形のSet-Tはno-go**" in full and "| S1u vs S1 |" in full
    assert "**小さい改善**" in fake(0.98)


def test_decode_check_accepts_quantisation_error_and_canonical_reorder_and_flags_a_wrong_value(tmp_path):
    import numpy as np
    import torch
    import yaml
    from plyfile import PlyData, PlyElement
    from gsclab.analysis import decode_check

    rng = np.random.default_rng(0)
    n, k, c, grid = 50, 4, 8, 0.01
    q = rng.choice(10_000, size=n, replace=False)
    anchor = np.stack([q % 20, (q // 20) % 25, q // 500], 1).astype(np.float32) * grid
    steps = {"feat": 0.25, "offset": 0.1, "gaussian_scaling": 0.05, "position_scaling": 0.05}
    state = {"anchor": anchor, "anchor_feat": rng.normal(size=(n, c)), "offset": rng.normal(size=(n, k, 3)),
             "log_position_scaling": rng.normal(size=(n, 1)), "log_gaussian_scaling": rng.normal(size=(n, 3)),
             "hard_offset_mask": np.arange(k)[None] < rng.integers(0, k + 1, n)[:, None]}   # first K slots (after 25K)
    state = {key: torch.tensor(v, dtype=torch.bool if v.dtype == bool else torch.float32) for key, v in state.items()}
    state.update({f"log_{name}_coding_scale": torch.tensor(float(np.log(1 / s))) for name, s in steps.items()})

    def write_run(name, perturb=None):
        run = tmp_path / name
        (run / "checkpoints").mkdir(parents=True)
        (run / "point_cloud").mkdir()
        torch.save({"model_state": state}, run / "checkpoints" / "final.pt")
        (run / "config.yaml").write_text(yaml.safe_dump({"model": {"anchor_grid_size": grid}}))
        order = rng.permutation(n)                                     # decoder order differs from training order
        quant = lambda x, s: (np.round(x / s + 0.3) - 0.3) * s           # grid offset by a "mean", error <= s/2
        feat = quant(state["anchor_feat"].numpy(), steps["feat"])
        offset = quant(state["offset"].numpy(), steps["offset"]) * state["hard_offset_mask"].numpy()[..., None]
        mask = state["hard_offset_mask"].numpy().copy()
        count = mask.sum(1)                                            # decoder: same K, active slots re-ordered
        slots = np.array([list(np.roll(np.arange(kk), 1)) + list(range(kk, k)) for kk in count])
        offset = np.take_along_axis(offset, slots[..., None], 1)
        if perturb:
            perturb(feat, offset)
        pos = quant(state["log_position_scaling"].numpy(), steps["position_scaling"])
        gs = quant(state["log_gaussian_scaling"].numpy(), steps["gaussian_scaling"])
        columns = {"x": anchor[:, 0], "y": anchor[:, 1], "z": anchor[:, 2]}
        flat = offset.transpose(0, 2, 1).reshape(n, -1)
        columns.update({f"f_offset_{i}": flat[:, i] for i in range(flat.shape[1])})
        columns.update({f"f_anchor_feat_{i}": feat[:, i] for i in range(c)})
        scale = np.concatenate([np.repeat(pos, 3, 1), gs], 1)
        columns.update({f"scale_{i}": scale[:, i] for i in range(6)})
        elements = np.empty(n, dtype=[(name, "f4") for name in columns])
        for name, values in columns.items():
            elements[name] = values[order]
        PlyData([PlyElement.describe(elements, "vertex")]).write(str(run / "point_cloud" / "decoded.ply"))
        torch.save(torch.tensor(mask[order]), run / "point_cloud" / "decoded_mask.pt")
        return run

    good = decode_check.check(write_run("good"))
    assert good["ok"] and good["coordinates"] and good["mask"] and good["offset_nearest"] <= 0.5 + 1e-3

    def wrong_feature(feat, offset):
        feat[3, 2] += 2 * steps["feat"]
    assert not decode_check.check(write_run("bad_feat", wrong_feature))["ok"]

    def wrong_offset(feat, offset):
        offset[int(np.argmax(state["hard_offset_mask"].numpy().sum(1))), 0, 1] += 3 * steps["offset"]
    assert not decode_check.check(write_run("bad_offset", wrong_offset))["ok"]

    # Orbit-T: the container holds the folded features (f Qᵀ)·s/s0, compared on the step 1/s0
    a, g = rng.normal(0, 0.3, size=(c, c)), rng.normal(0, 0.5, size=c)
    state["orbit_generator"], state["orbit_log_channel_scale"] = torch.tensor(a, dtype=torch.float32), torch.tensor(g, dtype=torch.float32)
    folded = decode_check.folded_features(state).numpy()

    def folded_decoder(feat, offset):
        feat[:] = (np.round(folded / steps["feat"] + 0.3) - 0.3) * steps["feat"]
    assert decode_check.check(write_run("orbit", folded_decoder))["ok"]
    assert not decode_check.check(write_run("orbit_unfolded"))["ok"]


def _reco_model_with_random_state(blocks=(8, 2), n=400, seed=0, module="gsclab.models.cosa_reco", **cfg):
    import importlib

    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.space_filling_curves import morton_encode_magicbits

    variant = importlib.import_module(module)
    torch.manual_seed(seed)
    model = variant.CompressedGaussianModel(variant.ModelConfig(reco_blocks=list(blocks), reco_channels=3, **cfg)).cuda()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    flat = torch.randperm(40 ** 3)[:n].cuda()
    coords = torch.stack((flat // 1600, (flat // 40) % 40, flat % 40), 1).to(torch.int32)
    coords = coords[torch.argsort(morton_encode_magicbits(coords, inverse=True))].contiguous()
    with torch.no_grad():
        model.origin = torch.zeros(3, dtype=torch.int32, device="cuda")
        model.coord_shape = coords.amax(0) + 1
        model.anchor_coords = coords
        model.set_anchor(coords.float() * model.anchor_grid_size)
        model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda"))
        model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda") * 0.3)
        model.offset_mask_logits = torch.nn.Parameter(torch.randn(n, k, device="cuda"))
        model.hard_offset_mask = torch.rand(n, k, device="cuda") > 0.5
        model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.2 - 3)
        model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.2 - 3)
        model.anchor_latents = torch.nn.Parameter(torch.randn(n, model.cfg.anchor_latent_channels, device="cuda"))
        model.initialize_anchor_buffers()
        model.anchor_coord_bitstream = model.encode_anchor_coord()
        model.reco_initialize()
        for code in model.reco_codes:
            code.normal_(0, 1.5)
        for p in model.reco_encoder[-1].parameters():
            p.normal_(0, 0.5)
    return model


def test_reco_switch_off_is_the_official_float_model():
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models.cosa_reco import CompressedGaussianModel, ModelConfig

    model = CompressedGaussianModel(ModelConfig())
    assert not model.reco_active and model.footer_streams == ()
    assert [n for n, _ in model.coded_model_parameters()] == [n for n, _ in Official(ModelConfig()).coded_model_parameters()]
    on = CompressedGaussianModel(ModelConfig(reco_blocks=[16]))
    assert on.footer_streams == ("reco_codes",)
    names = [n for n, _ in on.coded_model_parameters()]
    assert "reco_scale_param" in names and any(n.startswith("reco_encoder.") for n in names)
    assert all(p.abs().sum() == 0 for p in on.reco_encoder[-1].parameters())     # starts from the official context


def test_reco_roundtrip_decodes_codes_and_attributes_and_the_ledger_covers_the_footer():
    import torch
    from gsclab.bitstream import components, ledger
    from gsclab.models.cosa_reco import CompressedGaussianModel

    model = _reco_model_with_random_state()
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
        context = model.construct_anchor_context()[0]
    s = model.reco_coding_scale
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    assert torch.equal(decoded.anchor_coords, model.anchor_coords)
    for level, code in enumerate(model.reco_codes):
        assert torch.equal(decoded.reco_keys[level], torch.unique(model.reco_block_keys(level)))
        assert torch.equal(decoded.reco_codes[level], torch.round(code * s) / s)
    with torch.no_grad():
        assert torch.allclose(decoded.construct_anchor_context()[0], context, atol=1e-5)
        step = 1.0 / (model.log_feat_coding_scale.exp() + 1e-8)
        assert ((decoded.anchor_feat - model.anchor_feat).abs() <= step / 2 + 1e-4).all()
        assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
    parts = ledger(bitstream, model)
    assert parts["reco_codes"] > 0 and sum(components(parts).values()) == len(bitstream)


def test_reco_partition_survives_pruning_and_only_occupied_blocks_are_sent():
    import torch
    from gsclab.models.cosa_reco import CompressedGaussianModel

    model = _reco_model_with_random_state(blocks=(16,), n=300, seed=1)
    keep = torch.rand(model.anchor.shape[0], device="cuda") > 0.7
    with torch.no_grad():
        for name in ("anchor_feat", "offset", "offset_mask_logits", "log_position_scaling", "log_gaussian_scaling", "anchor_latents"):
            setattr(model, name, torch.nn.Parameter(getattr(model, name)[keep].contiguous()))
        model.hard_offset_mask = model.hard_offset_mask[keep].contiguous()
        model.set_anchor(model.anchor[keep])
        model.anchor_coords = model.anchor_coords[keep].contiguous()
        model.anchor_coord_bitstream = model.encode_anchor_coord()
        model.initialize_anchor_buffers()
    rows = model.reco_rows(0)                                   # rows still index the load-time partition
    assert torch.equal(model.reco_keys[0][rows], model.reco_block_keys(0))
    occupied = len(torch.unique(rows))
    assert occupied < len(model.reco_keys[0])
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    assert decoded.reco_codes[0].shape[0] == occupied


def test_reco_rate_charges_the_codes_and_their_gradient_reaches_them():
    import torch
    from types import SimpleNamespace

    model = _reco_model_with_random_state(blocks=(8,), n=200, seed=2)
    model.train()
    model.train_cfg = SimpleNamespace(position_scaling_ste_start=10_000)
    torch.manual_seed(3)
    rate, _ = model(rd_iteration=100)
    code_bits = model._reco_bits
    assert code_bits > 0
    rate.anchor_latent_bits.backward()
    assert model.reco_codes[0].grad is not None and model.reco_codes[0].grad.abs().sum() > 0
    assert model.reco_scale_param.grad is not None and model.reco_scale_param.grad.abs().sum() > 0


def test_orbit_reco_switches_are_those_of_each_method_and_off_is_the_official_float_model():
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models import cosa_orbit, cosa_reco
    from gsclab.models.cosa_orbit_reco import CompressedGaussianModel, ModelConfig

    mro = CompressedGaussianModel.__mro__
    assert mro.index(cosa_orbit.CompressedGaussianModel) < mro.index(cosa_reco.CompressedGaussianModel) < mro.index(Official)
    off = CompressedGaussianModel(ModelConfig())
    assert not off.orbit_active and not off.reco_active and off.footer_streams == ()
    assert [n for n, _ in off.coded_model_parameters()] == [n for n, _ in Official(ModelConfig()).coded_model_parameters()]
    orbit = CompressedGaussianModel(ModelConfig(orbit_rotation=True, orbit_channel_steps=True))
    assert orbit.orbit_active and orbit.footer_streams == ()
    both = CompressedGaussianModel(ModelConfig(orbit_rotation=True, orbit_channel_steps=True, reco_blocks=[16]))
    names = [n for n, _ in both.coded_model_parameters()]
    assert both.footer_streams == ("reco_codes",) and "reco_scale_param" in names
    assert not any(n.startswith(("orbit_", "reco_codes.")) for n in names)     # folded / sent in the footer


def test_orbit_reco_roundtrip_folds_the_gauge_and_decodes_the_codes():
    import torch
    from gsclab.bitstream import components, ledger
    from gsclab.models.cosa_orbit_reco import CompressedGaussianModel

    model = _reco_model_with_random_state(module="gsclab.models.cosa_orbit_reco", orbit_rotation=True, orbit_channel_steps=True)
    with torch.no_grad():
        model.orbit_generator.normal_(0, 0.3)
        model.orbit_log_channel_scale.normal_(0, 0.5)
    before = [t.detach().clone() for t in model.folded_tensors()]
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
        context = model.construct_anchor_context()[0]
        q = model.orbit_q()
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        folded = (model.anchor_feat @ q.T) * (model.feat_coding_scales() / s0)
    for value, saved in zip(model.folded_tensors(), before):        # the fold is undone after compress (the official
        assert torch.equal(value, saved)                             # compress still rounds other coded tensors to fp16)
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    s = model.reco_coding_scale
    for level, code in enumerate(model.reco_codes):
        assert torch.equal(decoded.reco_codes[level], torch.round(code * s) / s)
    with torch.no_grad():
        assert torch.allclose(decoded.construct_anchor_context()[0], context, atol=1e-5)
        assert ((decoded.anchor_feat - folded).abs() <= 0.5 / s0 + 1e-4).all()
        assert torch.allclose(decoded.orbit_q(), torch.eye(q.shape[0], device=q.device))
        assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
    parts = ledger(bitstream, model)
    assert parts["reco_codes"] > 0 and sum(components(parts).values()) == len(bitstream)


def test_e016_rule_follows_the_pre_registered_outcomes(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import reco_training as rt

    sizes = dict(zip(rt.LAMBDAS, (3.0e6, 1.35e6, 0.55e6)))
    psnrs = dict(zip(rt.LAMBDAS, (31.2, 30.9, 30.2)))

    def fake(r1_scale, complete=True):
        data = {}
        for arm, seeds in rt.SEEDS.items():
            for lam in rt.LAMBDAS:
                runs = []
                for seed in seeds:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{r1_scale}_{complete}"
                    d.mkdir(exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps({"offset_mask": 10, "offset_mask_cdf": 1, "offset": 50, "feat": 60,
                                                               "anchor_latent": 9, "gaussian_scaling": 20, "reco_codes": 2, "total": 200}))
                    scale = r1_scale if arm == "R1" else 1.0
                    present = complete or not (arm == "R1" and seed == 1)
                    runs.append({"dir": d, "bytes": sizes[lam] * scale * (1 + 0.002 * seed), "anchors": 100, "PSNR": psnrs[lam],
                                 "SSIM": psnrs[lam] / 34, "LPIPS": 1 - psnrs[lam] / 34} if present else None)
                data[(arm, lam)] = runs
        monkeypatch.setattr(rt, "cells", lambda: data)
        return rt.table()

    assert "R1の6 runが揃ってから" in fake(0.9, complete=False)
    assert "：成立" in fake(0.9) and "**ReCo-T（領域コード）をG3へ**" in fake(0.9)
    assert "**小さい改善**" in fake(0.98)
    assert "**この形のReCo-Tはno-go**" in fake(1.03)


def test_orbit_restore_brings_back_the_gauge_and_the_region_codes():
    import torch
    from gsclab.models.cosa_orbit_reco import CompressedGaussianModel

    model = _reco_model_with_random_state(module="gsclab.models.cosa_orbit_reco", orbit_rotation=True, orbit_channel_steps=True)
    model.optimizer = None
    with torch.no_grad():
        model.orbit_generator.normal_(0, 0.3)
        model.orbit_log_channel_scale.normal_(0, 0.5)
    checkpoint = model.checkpoint_dict(100)
    restored = CompressedGaussianModel(model.cfg).cuda()
    restored.restore_model_state(checkpoint)
    for name in ("orbit_generator", "orbit_log_channel_scale", "anchor_feat"):
        assert torch.equal(getattr(restored, name), getattr(model, name)), name
    for level, code in enumerate(model.reco_codes):
        assert torch.equal(restored.reco_codes[level], code)
    assert torch.allclose(restored.orbit_q(), model.orbit_q())


def _orbit_int_model_with_observed_quantizers(cfg, n=400, seed=0):
    """An Orbit-T int model with a random Morton-sorted state whose QAT observers have seen three forward passes."""
    from types import SimpleNamespace

    import torch
    from scaffold_codec.space_filling_curves import morton_encode_magicbits
    from scaffold_codec_int.qat import QATLinear
    from gsclab.models import cosa_orbit_int

    torch.manual_seed(seed)
    model = cosa_orbit_int.CompressedGaussianModel(cfg).cuda()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    flat = torch.randperm(40 ** 3)[:n].cuda()
    coords = torch.stack((flat // 1600, (flat // 40) % 40, flat % 40), 1).to(torch.int32)
    coords = coords[torch.argsort(morton_encode_magicbits(coords, inverse=True))].contiguous()
    with torch.no_grad():
        model.origin = torch.zeros(3, dtype=torch.int32, device="cuda")
        model.coord_shape = coords.amax(0) + 1
        model.anchor_coords = coords
        model.set_anchor(coords.float() * model.anchor_grid_size)
        model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda"))
        model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda") * 0.3)
        model.offset_mask_logits = torch.nn.Parameter(torch.randn(n, k, device="cuda"))
        model.hard_offset_mask = torch.rand(n, k, device="cuda") > 0.5
        model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.2 - 3)
        model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.2 - 3)
        model.anchor_latents = torch.nn.Parameter(torch.randn(n, model.cfg.anchor_latent_channels, device="cuda"))
        model.initialize_anchor_buffers()
        model.anchor_coord_bitstream = model.encode_anchor_coord()
    model.train_cfg = SimpleNamespace(position_scaling_ste_start=10_000)
    quantizers = [q for m in model.modules() if isinstance(m, QATLinear) for q in (m.activation_fake_quant, m.weight_fake_quant)]
    for q in quantizers:
        q.enable_fake_quant(True)
        q.enable_observer(True)
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(rd_iteration=100)
    for q in quantizers:
        q.enable_observer(False)
    return model


def test_orbit_int_folds_the_gauge_into_the_official_integer_container(monkeypatch, tmp_path):
    import torch
    from gsclab.paths import COSA_ROOT, ensure_cosa_importable

    ensure_cosa_importable()
    monkeypatch.chdir(COSA_ROOT)
    from gsclab.bitstream import components, ledger
    from gsclab.models import cosa_int, cosa_orbit_int
    from gsclab.models.cosa_orbit import RENDER_MLPS

    config = "config/codec30k_deep_blending.yaml"
    off = cosa_orbit_int.CompressedGaussianModel(cosa_orbit_int.load_config(config, [f"data.model_path={tmp_path}"]).model)
    xint = cosa_int.CompressedGaussianModel(cosa_int.load_config(config, [f"data.model_path={tmp_path}"]).model)
    assert not off.orbit_active
    assert list(off.make_integer_modules(False).state_dict()) == list(xint.make_integer_modules(False).state_dict())

    cfg = cosa_orbit_int.load_config(config, [f"data.model_path={tmp_path}", "model.orbit_rotation=true",
                                              "model.orbit_channel_steps=true"]).model
    model = _orbit_int_model_with_observed_quantizers(cfg)
    c = cfg.anchor_feat_channels
    with torch.no_grad():
        model.orbit_generator.normal_(0, 0.3)
        model.orbit_log_channel_scale.normal_(0, 0.5)
    model.eval()
    with torch.no_grad():
        q, s0 = model.orbit_q(), model.log_feat_coding_scale.exp() + 1e-8
        d = model.feat_coding_scales() / s0
        folded = (model.anchor_feat @ q.T) * d
        render = {name: getattr(model, name)[0].weight[:, :c] @ q.T / d for name in RENDER_MLPS}

        # the folded integer head: same int8 weights and biases, mean outputs scaled by d, scale indices unchanged
        unfolded_head = model.make_integer_modules(True)["feat_context_entropy"]
        saved = [t.detach().clone() for t in model.folded_tensors()]
        model.fold_gauge()
        folded_head = model.make_integer_modules(True)["feat_context_entropy"]
        for tensor, value in zip(model.folded_tensors(), saved):
            tensor.copy_(value)
        x = (torch.randn(300, cfg.anchor_context_channels, device="cuda") * (1 << 20)).to(torch.int32)
        before, after = unfolded_head.to("cuda")(x), folded_head.to("cuda")(x)
        assert torch.equal(after[:, c:], before[:, c:])
        last = folded_head[-1]
        unit = last.requant_mul[:c].double() / 2.0 ** int(last.requant_shift)    # output change per accumulator unit
        expected = before[:, :c].double() * d.double()
        assert ((after[:, :c].double() - expected).abs() <= 2 + unit).all()     # a bias at a rounding tie may move by one
        for (name, a), (_, b) in zip(unfolded_head.state_dict().items(), folded_head.state_dict().items()):
            if name.endswith(".weight"):
                assert torch.equal(a, b), name
            elif name.endswith(".bias"):
                assert (a.long() - b.long()).abs().max() <= 1, name

        saved = [t.detach().clone() for t in model.folded_tensors()]
        bitstream = model.compress()
    for tensor, value in zip(model.folded_tensors(), saved):      # the fold is undone after compress
        assert torch.equal(tensor, value)
    decoded = cosa_orbit_int.CompressedGaussianModel(cfg).cuda()
    decoded.decompress(bitstream)
    step = 1.0 / s0
    assert ((decoded.anchor_feat - folded).abs() <= step / 2 + 1e-4).all()
    for name in RENDER_MLPS:
        assert torch.allclose(getattr(decoded, name)[0].weight[:, :c], render[name].half().float(), rtol=1e-3, atol=1e-4)
    assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
    assert sum(components(ledger(bitstream, model)).values()) == len(bitstream)


def test_e018_rule_compares_the_combination_with_orbit_alone(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import orbit_reco as e018

    sizes = dict(zip(e018.LAMBDAS, (3.0e6, 1.35e6, 0.55e6)))
    psnrs = dict(zip(e018.LAMBDAS, (31.2, 30.9, 30.2)))
    parts = {"offset_mask": 10, "offset_mask_cdf": 1, "offset": 50, "feat": 60, "anchor_latent": 9, "anchor_latent_0": 5000,
             "anchor_latent_1": 4000, "anchor_latent_2": 100, "gaussian_scaling": 20, "reco_codes": 2, "total": 200}

    def fake(or_scale, complete=True):
        data = {}
        for arm, seeds in e018.SEEDS.items():
            for lam in e018.LAMBDAS:
                runs = []
                for seed in seeds:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{or_scale}_{complete}"
                    d.mkdir(exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps(parts))
                    scale = {"O0": 1.10, "R1": 1.05, "O3": 1.0}.get(arm, or_scale)     # OR is judged against O3 only
                    present = complete or not (arm == "OR" and seed == 1)
                    runs.append({"dir": d, "bytes": sizes[lam] * scale * (1 + 0.002 * seed), "anchors": 100, "PSNR": psnrs[lam],
                                 "SSIM": psnrs[lam] / 34, "LPIPS": 1 - psnrs[lam] / 34} if present else None)
                data[(arm, lam)] = runs
        monkeypatch.setattr(e018, "cells", lambda: data)
        return e018.table()

    assert "ORの6 runが揃ってから" in fake(0.9, complete=False)
    assert "| [2, 2, 2] |" in fake(0.9, complete=False)                 # live latent channels: streams >= 2,000 B
    assert "：成立" in fake(0.9) and "組み合わせ（OR）をG3の候補へ" in fake(0.9)
    assert "**Orbit-Tの上の小さい改善**" in fake(0.98)
    assert "**ReCo-Tの得はOrbit-Tの得と重なる**" in fake(1.03)       # better than O0 and R1, worse than O3


def test_e017_gate_and_h17_follow_the_pre_registered_rules(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import set_swap as sw

    sizes = dict(zip(sw.LAMBDAS, (3.0e6, 1.35e6, 0.55e6)))
    psnrs = dict(zip(sw.LAMBDAS, (31.2, 30.9, 30.2)))

    def fake(s2o_scale, gate_psnr, with_s1o=True):
        data = {}
        for arm, seeds in sw.SEEDS.items():
            scale = s2o_scale if arm == "S2o" else 1.0
            for lam in sw.LAMBDAS:
                runs = []
                for seed in seeds:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{s2o_scale}_{gate_psnr}_{with_s1o}"
                    d.mkdir(exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps({"offset_mask": 10, "offset_mask_cdf": 1, "offset": 50, "total": 200}))
                    psnr = gate_psnr if (arm, lam, seed) == sw.GATE_RUN else psnrs[lam]
                    present = with_s1o or arm != "S1o"
                    runs.append({"dir": d, "bytes": sizes[lam] * scale * (1 + 0.002 * seed), "anchors": 100, "PSNR": psnr,
                                 "SSIM": psnr / 34, "LPIPS": 1 - psnr / 34} if present else None)
                data[(arm, lam)] = runs
        monkeypatch.setattr(sw, "cells", lambda: data)
        monkeypatch.setattr(sw, "point", lambda path: data[(sw.GATE_RUN[0], sw.GATE_RUN[1])][sw.GATE_RUN[2]])
        return sw.table()

    monkeypatch.setattr(sw, "point", lambda path: None)
    assert sw.gate() is None and sw.main(["--gate"]) == 2
    assert "不成立 → 段階Bは回さない" in fake(0.9, 30.80)
    early = fake(0.9, 30.90, with_s1o=False)            # H17 needs only S2o and O0
    assert "成立 → 段階Bへ" in early and "**Set-T（コーデックの段でrendererを差し替える形）をG3へ**" in early
    assert "分解（記述）：12 runが揃ってから" in early
    full = fake(1.03, 30.90)
    assert "**この形のSet-Tはno-go**" in full and "| S2o vs S2 |" in full
    assert "**小さい改善**" in fake(0.98, 30.90)


def test_launch_reads_the_environment_without_holding_torch_or_the_card(tmp_path, monkeypatch):
    """The launcher's record names PyTorch's versions and the card without importing torch in its own process; the card is asked for once a boot, by another process."""
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", "import json, sys; from gsclab import launch; print(json.dumps([launch.torch_versions(), 'torch' in sys.modules]))"],
                         capture_output=True, text=True, check=True).stdout
    versions, imported = json.loads(out.strip().splitlines()[-1])
    import torch

    assert versions == {"torch": str(torch.__version__), "cuda": torch.version.cuda} and not imported
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    def asked(cmd, **k):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="a warning\nThe Card\n", stderr="")

    monkeypatch.setattr(launch.subprocess, "run", asked)
    assert [launch.gpu_name(tmp_path / "c") for _ in range(3)] == ["The Card"] * 3 and len(calls) == 1
    kept = tmp_path / "c" / "gpu_name.json"
    kept.write_text(json.dumps({"boot": "an earlier one", "name": "Another Card"}))
    assert launch.gpu_name(tmp_path / "c") == "The Card" and len(calls) == 2 and json.loads(kept.read_text())["name"] == "The Card"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert launch.gpu_name(tmp_path / "c") is None and len(calls) == 2


def test_launch_lock_skips_live_holders_and_takes_over_stale_locks(tmp_path):
    import os
    import subprocess
    import sys

    from gsclab import gpuroom

    assert launch.acquire_lock(tmp_path)
    assert (tmp_path / launch.LOCK_NAME).read_text() == str(os.getpid())
    assert not launch.acquire_lock(tmp_path)                    # held by a live process (this one)
    launch.release_lock(tmp_path)
    assert not (tmp_path / launch.LOCK_NAME).exists()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (tmp_path / launch.LOCK_NAME).write_text(str(dead.pid))     # its launcher is gone
    assert launch.acquire_lock(tmp_path)
    assert (tmp_path / launch.LOCK_NAME).read_text() == str(os.getpid())
    (tmp_path / launch.LOCK_NAME).write_text("1")               # someone else's live process (init)
    launch.release_lock(tmp_path)                               # never removes a lock it does not hold
    assert (tmp_path / launch.LOCK_NAME).exists() and not launch.acquire_lock(tmp_path)
    start = gpuroom._start_time(1)                              # a lock from before the last boot: its pid is another's
    os.utime(tmp_path / launch.LOCK_NAME, (start - 3600, start - 3600))
    assert launch.acquire_lock(tmp_path)
    assert (tmp_path / launch.LOCK_NAME).read_text() == str(os.getpid())


def test_an_earlier_attempt_s_launch_record_is_kept(tmp_path):
    import os

    launch.set_earlier_launch_aside(tmp_path)                                          # nothing to keep
    assert not list(tmp_path.iterdir())
    (tmp_path / "launch.json").write_text("first")
    os.utime(tmp_path / "launch.json", (1798218917, 1798218917))
    launch.set_earlier_launch_aside(tmp_path)
    assert not (tmp_path / "launch.json").exists()
    assert (tmp_path / "launch.earlier_20261225T171517.json").read_text() == "first"


def _prefix_model_with_random_state(n=300, seed=0, **cfg):
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.space_filling_curves import morton_encode_magicbits
    from gsclab.models.cosa_prefix import CompressedGaussianModel, ModelConfig

    torch.manual_seed(seed)
    model = CompressedGaussianModel(ModelConfig(**cfg)).cuda()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    flat = torch.randperm(40 ** 3)[:n].cuda()
    coords = torch.stack((flat // 1600, (flat // 40) % 40, flat % 40), 1).to(torch.int32)
    coords = coords[torch.argsort(morton_encode_magicbits(coords, inverse=True))].contiguous()
    with torch.no_grad():
        model.origin = torch.zeros(3, dtype=torch.int32, device="cuda")
        model.coord_shape = coords.amax(0) + 1
        model.anchor_coords = coords
        model.set_anchor(coords.float() * model.anchor_grid_size)
        model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda"))
        model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda") * 0.3)
        model.offset_mask_logits = torch.nn.Parameter(torch.ones(n, k, device="cuda"))    # COSA's initial value
        model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.2 - 3)
        model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.2 - 3)
        model.anchor_latents = torch.nn.Parameter(torch.randn(n, model.cfg.anchor_latent_channels, device="cuda"))
        model.initialize_anchor_buffers()
        model.anchor_coord_bitstream = model.encode_anchor_coord()
    return model


def test_nonincreasing_projection_is_isotonic_regression():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models.cosa_prefix import nonincreasing_projection

    def pool_adjacent_violators(row):
        blocks = []                                              # [sum, count], means non-increasing
        for value in row:
            blocks.append([value, 1])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
                total, count = blocks.pop()
                blocks[-1][0] += total
                blocks[-1][1] += count
        return [total / count for total, count in blocks for _ in range(count)]

    torch.manual_seed(0)
    x = torch.randn(500, 10, dtype=torch.float64)
    p = nonincreasing_projection(x)
    assert (p[:, 1:] <= p[:, :-1] + 1e-12).all()
    expected = torch.tensor([pool_adjacent_violators(row.tolist()) for row in x], dtype=torch.float64)
    assert torch.allclose(p, expected, atol=1e-10)
    assert torch.allclose(p.sum(1), x.sum(1))                    # the projection keeps each row's mean
    ordered = x.sort(1, descending=True).values
    assert torch.allclose(nonincreasing_projection(ordered), ordered)    # feasible rows stay where they are


def test_prefix_mask_stays_a_prefix_through_optimizer_steps_and_pruning():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.config import TrainConfig

    def steps(model, count=5):
        model.train()
        model.training_setup(TrainConfig())
        torch.manual_seed(1)
        for _ in range(count):
            for group in model.optimizer.param_groups:
                group["lr"] = 0.5                                # large steps: violations every time
            model.optimizer.zero_grad(set_to_none=True)
            model.offset_mask_logits.grad = torch.randn_like(model.offset_mask_logits)
            model.optimizer.step()
        return model.offset_mask_logits.detach()

    on = _prefix_model_with_random_state(set_prefix_mask=True)
    logits = steps(on)
    assert (logits[:, 1:] <= logits[:, :-1] + 1e-6).all()
    hard = logits.sigmoid() > on.cfg.offset_mask_threshold
    counts = hard.sum(1)
    assert torch.equal(hard, torch.arange(hard.shape[1], device="cuda")[None, :] < counts[:, None])   # prefixes
    assert len(torch.unique(counts)) > 1                                 # the steps did move the boundaries
    on.apply_offset_mask(finalize=False, preserve_optimizer=1)          # pruning rebuilds the optimizer
    on.optimizer.zero_grad(set_to_none=True)
    on.offset_mask_logits.grad = torch.randn_like(on.offset_mask_logits)
    on.optimizer.step()
    after = on.offset_mask_logits.detach()
    assert (after[:, 1:] <= after[:, :-1] + 1e-6).all()                 # the hook survived the rebuild

    off = _prefix_model_with_random_state(set_prefix_mask=False)
    logits = steps(off)
    assert (logits[:, 1:] > logits[:, :-1] + 1e-6).any()                # the official mask is not constrained


def test_prefix_mask_off_is_the_official_float_model_and_the_official_decoder_reads_it():
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models.cosa_prefix import ModelConfig, CompressedGaussianModel

    assert [n for n, _ in CompressedGaussianModel(ModelConfig()).coded_model_parameters()] == \
        [n for n, _ in Official(ModelConfig()).coded_model_parameters()]
    model = _prefix_model_with_random_state(set_prefix_mask=True)
    k = model.cfg.n_offsets
    counts = torch.randint(1, k + 1, (model.anchor.shape[0],), device="cuda")
    model.hard_offset_mask = torch.arange(k, device="cuda")[None, :] < counts[:, None]
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
    decoded = Official(ModelConfig()).cuda()                             # the official decoder, unchanged
    decoded.decompress(bitstream)
    assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
    parts = ledger(bitstream, decoded)
    assert sum(components(parts).values()) == len(bitstream)


def test_e020_rule_compares_the_learned_rotation_with_the_klt(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import orbit_klt as e020

    sizes = dict(zip(e020.LAMBDAS, (4.0e6, 2.0e6, 0.75e6)))
    psnrs = dict(zip(e020.LAMBDAS, (32.1, 31.8, 30.8)))
    parts = {"anchor_latent": 9, "anchor_latent_0": 5000, "anchor_latent_1": 4000, "anchor_latent_2": 100, "feat": 60, "total": 200}

    def fake(scale, complete=True):   # scale[arm] = size factor at equal quality
        data = {}
        for arm in e020.ARMS:
            for lam in e020.LAMBDAS:
                runs = []
                for seed in e020.SEEDS:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{sorted(scale.items())}_{complete}"
                    d.mkdir(exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps(parts))
                    present = complete or not (arm == "OK" and seed == 1)
                    runs.append({"dir": d, "bytes": sizes[lam] * scale[arm] * (1 + 0.002 * seed), "PSNR": psnrs[lam],
                                 "SSIM": psnrs[lam] / 34, "LPIPS": 1 - psnrs[lam] / 34} if present else None)
                data[(arm, lam)] = runs
        monkeypatch.setattr(e020, "cells", lambda: data)
        return e020.table()

    base = {"O0": 1.0, "O1": 0.97, "O3": 0.92}
    assert "OKの6 runが揃ってから" in fake({**base, "OK": 0.96}, complete=False)
    assert "| [2, 2] |" in fake({**base, "OK": 0.96}, complete=False)
    assert "**学習する回転は、固定したKLTより良い**" in fake({**base, "OK": 0.96})        # O3 4% smaller than OK
    assert "学習する回転はKLTより良くない**" in fake({**base, "OK": 0.92})             # OK = O3, 5% below O1
    assert "**KLTはステップだけより良くもなく" in fake({**base, "O3": 0.95, "OK": 0.96})  # O3 vs OK −1.0%, OK vs O1 −1.0%


def test_e019_rule_needs_both_scenes_and_uses_e004_baselines_where_registered(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import orbit_int as e019

    assert "E004" in str(e019.run_dir("deep_blending", "playroom", "F2", "0.004", 1))
    assert "E019" in str(e019.run_dir("deep_blending", "playroom", "F2", "0.016", 1))
    assert "E019" in str(e019.run_dir("mipnerf360", "room", "F2", "0.002", 0))
    parts = {"anchor_latent": 9, "anchor_latent_0": 5000, "feat": 60, "total": 200}

    def fake(scale, complete=True):   # scale[scene] = OI size factor vs F2 at equal quality
        def cells(dataset, scene):
            lambdas = e019.SCENES[(dataset, scene)]
            base = dict(zip(lambdas, (3.0e6, 1.4e6, 0.6e6)))
            psnr = dict(zip(lambdas, (31.0, 30.5, 29.8)))
            out = {}
            for arm in e019.ARMS:
                for lam in lambdas:
                    runs = []
                    for seed in e019.SEEDS:
                        d = tmp_path / f"{scene}_{arm}_{lam}_{seed}_{sorted(scale.items())}_{complete}"
                        d.mkdir(parents=True, exist_ok=True)
                        (d / "ledger.json").write_text(json.dumps(parts))
                        present = complete or not (scene == "room" and arm == "OI" and seed == 1)
                        factor = scale[scene] if arm == "OI" else 1.0
                        runs.append({"dir": d, "bytes": base[lam] * factor * (1 + 0.002 * seed), "PSNR": psnr[lam],
                                     "SSIM": psnr[lam] / 34, "LPIPS": 1 - psnr[lam] / 34} if present else None)
                    out[(arm, lam)] = runs
            return out
        monkeypatch.setattr(e019, "cells", cells)
        monkeypatch.setattr(e019, "official_int", lambda dataset, scene, lam: None)
        return e019.table()

    assert "2シーンの24 runが揃ってから" in fake({"playroom": 0.9, "room": 0.9}, complete=False)
    assert "**Orbit-Tは整数版でも効く" in fake({"playroom": 0.9, "room": 0.92})
    assert "**整数版では小さい改善**" in fake({"playroom": 0.9, "room": 0.98})      # room only −2%
    assert "**整数版への移植で得が失われる**" in fake({"playroom": 0.9, "room": 1.03})


def _orbit_gl_model_with_random_state(n=300, seed=0, module="gsclab.models.cosa_orbit_gl", **cfg):
    import importlib
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.space_filling_curves import morton_encode_magicbits
    variant = importlib.import_module(module)
    CompressedGaussianModel, ModelConfig = variant.CompressedGaussianModel, variant.ModelConfig

    torch.manual_seed(seed)
    model = CompressedGaussianModel(ModelConfig(**cfg)).cuda()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    torch.manual_seed(seed + 1000)               # the scene does not depend on how many networks the variant has
    flat = torch.randperm(40 ** 3)[:n].cuda()
    coords = torch.stack((flat // 1600, (flat // 40) % 40, flat % 40), 1).to(torch.int32)
    coords = coords[torch.argsort(morton_encode_magicbits(coords, inverse=True))].contiguous()
    with torch.no_grad():
        model.origin = torch.zeros(3, dtype=torch.int32, device="cuda")
        model.coord_shape = coords.amax(0) + 1
        model.anchor_coords = coords
        model.set_anchor(coords.float() * model.anchor_grid_size)
        model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda") @ torch.randn(c, c, device="cuda"))
        model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda") * 0.3)
        model.offset_mask_logits = torch.nn.Parameter(torch.ones(n, k, device="cuda"))
        model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.2 - 3)
        model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.2 - 3)
        model.anchor_latents = torch.nn.Parameter(torch.randn(n, model.cfg.anchor_latent_channels, device="cuda"))
        model.initialize_anchor_buffers()
        model.anchor_coord_bitstream = model.encode_anchor_coord()
        model.hard_offset_mask = torch.rand(n, k, device="cuda") < 0.6
        if getattr(model.cfg, "orbit_klt", False):
            from gsclab.models.cosa_orbit_klt import klt_basis
            model.orbit_klt_basis.copy_(klt_basis(model.anchor_feat))
        if getattr(model.cfg, "orbit_linear", False):
            model.orbit_linear_generator.normal_(0, 0.15)    # a general, non-orthogonal M
        model.log_feat_coding_scale.fill_(2.0)
    return model


def test_orbit_linear_fold_keeps_the_coded_symbols_and_the_render_mlp_outputs():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.analysis import decode_check
    from gsclab.models.cosa_orbit import RENDER_MLPS
    from gsclab.models.cosa_orbit_gl import CompressedGaussianModel, ModelConfig
    from gsclab.models.cosa_orbit_klt import klt_basis

    for klt in (False, True):
        torch.manual_seed(0)
        model = CompressedGaussianModel(ModelConfig(orbit_linear=True, orbit_klt=klt)).double()
        c = model.cfg.anchor_feat_channels
        with torch.no_grad():
            model.anchor_feat = torch.nn.Parameter(torch.randn(300, c, dtype=torch.double) @ torch.randn(c, c, dtype=torch.double))
            if klt:
                model.orbit_klt_basis.copy_(klt_basis(model.anchor_feat).double())
            model.orbit_linear_generator.normal_(0, 0.15)
            for p in model.feat_context_entropy.parameters():
                p.normal_(0, 0.3)
            m = model.orbit_m()
            gram = m @ m.T
            assert (gram - torch.diag(torch.diag(gram))).abs().max() > 1e-2        # rows not orthogonal: not diag(d) Q
            context = torch.randn(300, model.cfg.anchor_context_channels, dtype=torch.double)
            extra = {name: torch.randn(300, getattr(model, name)[0].in_features - c, dtype=torch.double) for name in RENDER_MLPS}
            s0 = model.log_feat_coding_scale.exp() + 1e-8
            mean = model.feat_context_entropy(context)[:, :c]
            symbols = ((model.anchor_feat @ m.T - mean) * s0).round()
            decoded = (mean + symbols / s0) @ torch.linalg.inv(m).T
            before = {name: getattr(model, name)(torch.cat((decoded, extra[name]), 1)) for name in RENDER_MLPS}
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            model.fold_gauge()
            assert torch.allclose(model.orbit_m(), torch.eye(c, dtype=torch.double))
            folded_mean = model.feat_context_entropy(context)[:, :c]
            assert torch.equal(folded_mean, mean)                                  # the head already predicts z
            folded_symbols = ((model.anchor_feat - folded_mean) * s0).round()
            assert torch.equal(folded_symbols, symbols)
            for name in RENDER_MLPS:
                after = getattr(model, name)(torch.cat((mean + folded_symbols / s0, extra[name]), 1))
                assert torch.allclose(after, before[name], atol=1e-8)
            assert torch.allclose(decode_check.folded_features(state), model.anchor_feat, atol=1e-8)


def test_orbit_linear_training_noise_is_the_decoded_noise_and_the_official_decoder_reads_the_stream():
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models.cosa_orbit_gl import ModelConfig

    from scaffold_codec.config import TrainConfig

    model = _orbit_gl_model_with_random_state(orbit_linear=True, orbit_klt=True)
    model.train_cfg = TrainConfig()                                                # training_attrs reads the STE start
    c = model.cfg.anchor_feat_channels
    with torch.no_grad():
        m = model.orbit_m()
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        u = torch.rand_like(model.anchor_feat) - 0.5
        zero = lambda t: torch.zeros_like(t)
        attrs = model.training_attrs(1, (u, zero(model.offset), zero(model.log_position_scaling),
                                         zero(model.log_position_scaling), zero(model.log_gaussian_scaling)))
        assert torch.allclose(attrs[0], (model.anchor_feat @ m.T + u / s0) @ torch.linalg.inv(m).T, atol=1e-4)
        folded = model.anchor_feat @ m.T
    before = [t.detach().clone() for t in model.folded_tensors()]
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
    for value, saved in zip(model.folded_tensors(), before):                       # the fold is undone after compress
        assert torch.equal(value, saved)
    decoded = Official(ModelConfig()).cuda()                                       # the official decoder, unchanged
    decoded.decompress(bitstream)
    assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
    assert ((decoded.anchor_feat - folded).abs() <= 0.5 / s0 + 1e-4).all()
    with torch.no_grad():                                                          # render MLPs read decoded z with W M⁻¹
        x = torch.cat((decoded.anchor_feat, torch.randn(len(folded), decoded.mlp_color[0].in_features - c, device="cuda")), 1)
        y = torch.cat((decoded.anchor_feat @ torch.linalg.inv(m).T, x[:, c:]), 1)
        assert torch.allclose(decoded.mlp_color(x), model.mlp_color(y), atol=2e-2)   # fp16-coded MLP weights
    parts = ledger(bitstream, decoded)
    assert sum(components(parts).values()) == len(bitstream)


def test_orbit_gl_switches_off_is_the_official_float_model_and_the_config_rules(monkeypatch, tmp_path):
    import pytest as _pytest
    from gsclab.paths import COSA_ROOT, ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models.cosa_orbit_gl import CompressedGaussianModel, ModelConfig, load_config

    model = CompressedGaussianModel(ModelConfig())
    assert not model.orbit_active
    assert [n for n, _ in model.coded_model_parameters()] == [n for n, _ in Official(ModelConfig()).coded_model_parameters()]
    monkeypatch.chdir(COSA_ROOT)
    config, path = "config/codec30k_mipnerf360.yaml", [f"data.model_path={tmp_path}"]
    cfg = load_config(config, path + ["model.orbit_klt=true", "model.orbit_rotation=true", "model.orbit_channel_steps=true"])
    assert cfg.model.orbit_klt and cfg.model.orbit_rotation            # the KLT-started rotation is allowed here
    assert load_config(config, path + ["model.orbit_linear=true", "model.orbit_klt=true"]).model.orbit_linear
    with _pytest.raises(AssertionError):
        load_config(config, path + ["model.orbit_linear=true", "model.orbit_channel_steps=true"])


def test_e021_rules_pick_the_orbit_method(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import orbit_gl as e021

    sizes = dict(zip(e021.LAMBDAS, (4.0e6, 2.0e6, 0.75e6)))
    psnrs = dict(zip(e021.LAMBDAS, (32.1, 31.8, 30.8)))
    parts = {"anchor_latent": 9, "anchor_latent_0": 5000, "anchor_latent_1": 4000, "feat": 60, "total": 200}

    def fake(scale, complete=True):   # scale[arm] = size factor at equal quality
        data = {}
        for arm in e021.ARMS:
            for lam in e021.LAMBDAS:
                runs = []
                for seed in e021.SEEDS:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{sorted(scale.items())}_{complete}"
                    d.mkdir(exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps(parts))
                    present = complete or not (arm == "OL" and seed == 1)
                    runs.append({"dir": d, "bytes": sizes[lam] * scale[arm] * (1 + 0.002 * seed), "PSNR": psnrs[lam],
                                 "SSIM": psnrs[lam] / 34, "LPIPS": 1 - psnrs[lam] / 34} if present else None)
                data[(arm, lam)] = runs
        monkeypatch.setattr(e021, "cells", lambda: data)
        return e021.table()

    base = {"O0": 1.0, "O1": 0.97, "O3": 0.92, "OK": 0.92}
    text = fake({**base, "OL": 0.88, "OKR": 0.92}, complete=False)
    assert "OLの6 runが揃ってから" in text and "H21-K（OKR vs OK" in text and "12 runが揃ってから" in text
    text = fake({**base, "OL": 0.88, "OKR": 0.92})                           # OL 4% below O3, OKR = OK
    assert "H21-L（OL vs O3：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0）：成立" in text and "**OL（一般の線形ゲージ）をOrbitの方法にする**" in text
    assert "**OKRを方法の候補にする**" in fake({**base, "OL": 0.92, "OKR": 0.88})             # OKR below OK and O3
    assert "**方法はO3のまま**" in fake({**base, "OK": 0.97, "OL": 0.92, "OKR": 0.94})         # OKR below OK, above O3
    assert "**OLをOrbitの方法にする**" in fake({**base, "OL": 0.86, "OKR": 0.88})             # both hold, OL smaller
    assert "Orbit-Tを改善しない**" in fake({**base, "OL": 0.92, "OKR": 0.92})


def test_reco_steps_at_zero_are_the_base_codec_bit_for_bit_and_off_is_official():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.entropy import IndexedGaussianCoder
    from scaffold_codec.model import CompressedGaussianModel as Official
    from gsclab.models.cosa_reco_steps import CompressedGaussianModel, ModelConfig

    off = CompressedGaussianModel(ModelConfig())
    assert not off.reco_steps_active and isinstance(off.gaussian_coder_class(4), IndexedGaussianCoder)
    assert [n for n, _ in off.coded_model_parameters()] == [n for n, _ in Official(ModelConfig()).coded_model_parameters()]
    streams = ["offset", "gaussian_scaling", "feat"]
    for orbit in ({}, {"orbit_rotation": True, "orbit_channel_steps": True}):
        base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_gl", **orbit)
        steps = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_steps", reco_step_streams=streams, **orbit)
        with torch.no_grad():
            if orbit:
                for m in (base, steps):
                    m.orbit_generator.copy_(torch.randn(m.orbit_generator.shape, device="cuda",
                                                        generator=torch.Generator("cuda").manual_seed(1)) * 0.3)
                    m.orbit_log_channel_scale.copy_(torch.linspace(-0.5, 0.5, len(m.orbit_log_channel_scale), device="cuda"))
            state = {k: v for k, v in base.state_dict().items()}
            steps.load_state_dict(state, strict=False)                 # same networks; the step head stays at zero
        base.eval(), steps.eval()
        with torch.no_grad():
            a, b = base.compress(), steps.compress()
        head = sum(p.numel() for p in steps.reco_step_head.parameters()) * 2   # fp16 head in the model state
        assert len(b) == len(a) + head
        assert torch.all(steps._reco_log_steps == 0)
        # every byte after the header and the model state is the same: zero step factors are the base codec
        tail = len(a) - base.coded_model_bits() // 8 - 64                 # the header is < 64 bytes
        assert b[-tail:] == a[-tail:]


def test_reco_steps_roundtrip_dequantises_with_the_per_anchor_steps():
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models.cosa_reco_steps import CompressedGaussianModel

    streams = ["offset", "gaussian_scaling", "feat"]
    for orbit in ({}, {"orbit_rotation": True, "orbit_channel_steps": True}):
        model = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_steps", reco_step_streams=streams, **orbit)
        with torch.no_grad():
            for p in model.reco_step_head.parameters():
                p.normal_(0, 0.5)                                        # step factors that vary across anchors
            if orbit:
                model.orbit_generator.normal_(0, 0.3)
                model.orbit_log_channel_scale.normal_(0, 0.4)
            model.log_offset_coding_scale.fill_(3.0)
            model.log_gaussian_scaling_coding_scale.fill_(3.0)
        model.eval()
        with torch.no_grad():
            bitstream = model.compress()
            log_steps = model._reco_log_steps.clone()
            assert log_steps.std(0).min() > 0.05
            y, s = model.coded_feature()
            s0 = model.log_feat_coding_scale.exp() + 1e-8
            folded = y * (s / s0)                                       # what Orbit's fold writes (y for the official form)
        decoded = CompressedGaussianModel(model.cfg).cuda()
        decoded.decompress(bitstream)
        assert torch.allclose(decoded._reco_log_steps, log_steps)      # the decoder derives the same steps
        assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
        g = log_steps.exp()
        col = model.reco_step_columns
        tol = 1e-4
        assert ((decoded.anchor_feat - folded).abs() <= 0.5 / (s0 * g[:, col["feat"], None]) + tol).all()
        s_gs = model.log_gaussian_scaling_coding_scale.exp() + 1e-8
        assert ((decoded.log_gaussian_scaling - model.log_gaussian_scaling).abs()
                <= 0.5 / (s_gs * g[:, col["gaussian_scaling"], None]) + tol).all()
        s_off = model.log_offset_coding_scale.exp() + 1e-8
        active = model.hard_offset_mask[:, :, None].expand_as(model.offset)
        bound = (0.5 / (s_off * g[:, col["offset"], None, None])).expand_as(model.offset)
        assert ((decoded.offset - model.offset).abs()[active] <= bound[active] + tol).all()
        assert g.max() > 1.2 and g.min() < 0.8                       # finer and coarser steps than the official ones
        parts = ledger(bitstream, decoded)
        assert sum(components(parts).values()) == len(bitstream)


def test_reco_steps_training_noise_and_bits_follow_the_steps():
    import math
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.config import TrainConfig
    from gsclab.models.cosa_reco_steps import INDEX_STEP

    model = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_steps", reco_step_streams=["feat", "gaussian_scaling"])
    model.train_cfg = TrainConfig()
    with torch.no_grad():
        for p in model.reco_step_head.parameters():
            p.normal_(0, 0.5)
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    model.train()
    rate, noise = model(1)
    g = model._reco_log_steps.exp()
    col = model.reco_step_columns
    u = noise[0] * g[:, col["feat"], None]                       # the attribute noise is u / g, u ~ U(−½, ½)
    assert u.abs().max() <= 0.5 + 1e-6 and abs(float(u.std()) - 12 ** -0.5) < 0.01
    v = noise[4] * g[:, col["gaussian_scaling"], None]
    assert v.abs().max() <= 0.5 + 1e-6
    assert noise[1].abs().max() <= 0.5 + 1e-6                     # offsets are not adapted here
    assert rate.feat_bits.requires_grad and torch.isfinite(rate.feat_bits)
    assert INDEX_STEP == pytest.approx(math.log(2560.0) / 127)

    model.eval()                                                  # rounded symbols: the bits by hand
    with torch.no_grad():
        rate, _ = model(1)
        context = model.construct_anchor_context()[0]
        mean, index = model.feat_context_entropy(context).chunk(2, 1)
        log_g = model._reco_log_steps[:, col["feat"], None]
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        symbols = ((model.anchor_feat - mean) * s0 * log_g.exp()).round()
        expected = -gaussian_log_prob(symbols, indexed_gaussian_scale((index + log_g / INDEX_STEP).round())).sum() / math.log(2.0)
    assert float(rate.feat_bits) == pytest.approx(float(expected), rel=1e-6)


def test_e022_rules_pick_the_reco_steps_form(monkeypatch, tmp_path):
    import json
    from gsclab.analysis import reco_steps as e022

    assert "E022" in str(e022.run_dir("RS", "0.002", 0)) and "_rotsteps_og_seed0" in str(e022.run_dir("RS", "0.002", 0))
    assert "E013" in str(e022.run_dir("O3", "0.002", 1))
    sizes = dict(zip(e022.LAMBDAS, (4.0e6, 2.0e6, 0.75e6)))
    psnrs = dict(zip(e022.LAMBDAS, (32.1, 31.8, 30.8)))
    parts = {"anchor_latent": 9, "anchor_latent_0": 5000, "anchor_latent_1": 4000, "feat": 60, "offset": 50,
             "gaussian_scaling": 20, "total": 200}

    def fake(scale, complete=True):
        data = {}
        for arm in e022.ARMS:
            for lam in e022.LAMBDAS:
                runs = []
                for seed in e022.SEEDS:
                    d = tmp_path / f"{arm}_{lam}_{seed}_{sorted(scale.items())}_{complete}"
                    d.mkdir(exist_ok=True)
                    (d / "ledger.json").write_text(json.dumps(parts))
                    present = complete or not (arm == "RSF" and seed == 1)
                    runs.append({"dir": d, "bytes": sizes[lam] * scale[arm] * (1 + 0.002 * seed), "PSNR": psnrs[lam],
                                 "SSIM": psnrs[lam] / 34, "LPIPS": 1 - psnrs[lam] / 34} if present else None)
                data[(arm, lam)] = runs
        monkeypatch.setattr(e022, "cells", lambda: data)
        return e022.table()

    base = {"O0": 1.0, "O3": 0.92}
    text = fake({**base, "RS": 0.88, "RSF": 0.92}, complete=False)
    assert "H22-S（RS vs O3：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0）：成立" in text and "RSFの6 runが揃ってから" in text
    assert "**ReCo-S（offset・Gaussのスケール）はOrbit-Tに得を足す**" in fake({**base, "RS": 0.88, "RSF": 0.92})
    assert "**得は特徴のステップから来る**" in fake({**base, "RS": 0.92, "RSF": 0.88})
    assert "**RSF（特徴も含める）をReCo-Sの形にする**" in fake({**base, "RS": 0.88, "RSF": 0.86})
    assert "**RS（offset・Gaussのスケール）をReCo-Sの形にする**" in fake({**base, "RS": 0.86, "RSF": 0.88})
    assert "Orbit-Tを改善しない**" in fake({**base, "RS": 0.92, "RSF": 0.93})


def test_pool_admits_by_reserved_memory_holds_slots_and_resumes(monkeypatch, tmp_path):
    import json
    import sys
    from gsclab import pool

    spec = lambda gb, name="j": pool.Spec(id=name, gb=gb, argv=[])
    assert pool.admits(spec(15.5), [spec(5.0)], 0, 4.5, 3, 21.5, 6.5)           # large + small
    assert not pool.admits(spec(15.5), [spec(6.8)], 0, 4.5, 3, 21.5, 6.5)       # 22.3 GB reserved
    assert not pool.admits(spec(5.0), [spec(6.0)] * 3, 0, 8.0, 3, 21.5, 6.5)    # no slot
    assert not pool.admits(spec(5.0), [], 0, 18.0, 3, 21.5, 6.5)                # what the GPU reports in use
    assert not pool.admits(spec(8.0), [], 3, 15.0, 3, 21.5, 6.5, held=[6.5] * 3)  # three holds fill the slots
    assert pool.admits(spec(8.0), [], 2, 13.0, 3, 21.5, 6.5, held=[6.5] * 2)    # 13 + 8 GB
    assert not pool.admits(spec(8.0), [], 3, 13.0, 3, 21.5, 6.5, held=[6.5] * 2)  # one more process outside the holds
    log = tmp_path / "queue.log"
    log.write_text("training...\n")
    released = set()
    holds = [f"{log}:queue 0 done:6.5"]
    assert pool.active_holds(holds, released) == [6.5]
    log.write_text("training...\n[t] queue 0 done\n")
    assert pool.active_holds(holds, released) == [] and released == set(holds)

    out = lambda name: tmp_path / "runs" / name
    write = "import pathlib, sys; p = pathlib.Path(sys.argv[1]); p.mkdir(parents=True, exist_ok=True); (p / 'results.json').write_text('{}')"
    out("done").mkdir(parents=True)
    (out("done") / "results.json").write_text("{}")
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text("\n".join([pool.job_line("a", 5, [sys.executable, "-c", write, out("a")], out("a")),
                               pool.job_line("done", 5, [sys.executable, "-c", "raise SystemExit(3)"], out("done")),
                               pool.job_line("bad", 5, [sys.executable, "-c", "raise SystemExit(2)"], out("bad")),
                               pool.job_line("b", 5, [sys.executable, "-c", write, out("b")], out("b"))]) + "\n")
    monkeypatch.setattr(pool, "gpu_state", lambda: (0.0, []))
    monkeypatch.setattr(pool, "LOGS", tmp_path / "logs")
    after = tmp_path / "after.txt"
    code = pool.main([str(jobs), "--slots", "2", "--poll", "0.01", "--stagger", "0", "--after", f"echo x >> {after}"])
    assert code == 1                                                   # "bad" failed and is not retried
    assert (out("a") / "results.json").exists() and (out("b") / "results.json").exists()
    assert after.read_text().count("x") == 3                           # a, bad, b ("done" was skipped)
    assert (tmp_path / "logs" / "pool" / "jobs" / "bad.log").exists()
    jobs.write_text(jobs.read_text() + "{not json\n")
    try:
        pool.read_jobs(jobs)
        raise AssertionError("a malformed job file must not parse")
    except json.JSONDecodeError:
        pass


def test_e023_rules_judge_each_dataset_on_its_average_curve(monkeypatch):
    from gsclab.analysis import heldout as e023
    from gsclab.jobs import cosa_job

    job = cosa_job("tandt", "truck", 0.004, "orbit", "E023", list(e023.ORBIT_OVERRIDES) + ["train.seed=0"], "_rotsteps_seed0")
    assert job.output == e023.run_dir("tandt", "truck", "O3", "0.004")
    sizes = {"mipnerf360": (4.0e6, 2.0e6, 0.75e6), "tandt": (9.0e6, 4.0e6, 1.5e6), "deep_blending": (6e6, 3e6, 1e6)}
    psnrs = {"mipnerf360": (27.1, 26.8, 26.0), "tandt": (24.2, 23.8, 22.9), "deep_blending": (31.0, 30.6, 29.8)}

    def fake(scale, complete=True):   # scale[dataset] = O3 size factor at equal quality (the same in every scene)
        def curves(dataset, scenes):
            data = {}
            for k, s in enumerate(scenes):
                for arm in e023.ARMS:
                    factor = scale[dataset] if arm == "O3" else 1.0
                    data[(arm, s)] = [{"bytes": b * factor * (1 + 0.1 * k), "PSNR": p + 0.3 * k, "SSIM": (p + 0.3 * k) / 34,
                                       "LPIPS": 1 - (p + 0.3 * k) / 34}
                                      for b, p in zip(sizes[dataset], psnrs[dataset])]
            if not complete and dataset == "tandt":
                data[("O3", scenes[-1])][0] = None
            return data
        monkeypatch.setattr(e023, "curves", curves)
        return e023.table()

    text = fake({"mipnerf360": 0.94, "tandt": 0.94, "deep_blending": 0.9}, complete=False)
    assert "H23-M（mipnerf360の平均曲線：PSNR BD ≤ −5%、SSIM・LPIPS ≤ 0）：成立" in text
    assert "H23-T：tandtの12 runが揃ってから" in text and "両方のデータセットが揃ってから" in text
    text = fake({"mipnerf360": 0.94, "tandt": 0.94, "deep_blending": 0.9})
    assert "両方のデータセットでGo基準（−5%）を満たす**" in text and "| deep_blending | 2（開発 2） |" in text
    assert "Go基準を満たすのはmipnerf360だけ" in fake({"mipnerf360": 0.94, "tandt": 0.97, "deep_blending": 0.9})
    assert "**開発に使っていないシーンでは、小さい改善**" in fake({"mipnerf360": 0.97, "tandt": 0.97, "deep_blending": 0.9})
    assert "持ち越されない**" in fake({"mipnerf360": 0.97, "tandt": 1.01, "deep_blending": 0.9})


def test_pool_does_not_start_a_job_whose_earlier_process_still_runs(tmp_path):
    import subprocess
    import sys
    from gsclab import pool

    out = tmp_path / "run"
    spec = pool.Spec(id="x", gb=5, argv=[], output=str(out))
    assert not spec.running_elsewhere()
    alive = subprocess.Popen([sys.executable, "-c", "import time, sys; time.sleep(30)", str(out)])
    try:
        spec.lock().write_text(f"{alive.pid}\n")
        assert spec.running_elsewhere()
        other = pool.Spec(id="y", gb=5, argv=[], output=str(tmp_path / "other"))
        other.lock().write_text(f"{alive.pid}\n")                  # a pid that now belongs to another job
        assert not other.running_elsewhere()
    finally:
        alive.kill()
        alive.wait()
    assert not spec.running_elsewhere()


def test_step_oracle_allocation_and_high_rate_prediction():
    """E024: the oracle is the high-rate optimum ½(ln w − m), unseen anchors get −R, the prediction is ½·log2(AM/GM),
    and at l = 0 the bits are COSA's own."""
    import math

    import torch

    from gsclab.paths import ensure_cosa_importable
    from gsclab.probes import step_oracle

    ensure_cosa_importable()
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    w = torch.tensor([1.0, 4.0, 0.0, 16.0], dtype=torch.float64)
    count = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    ell = step_oracle.oracle_log_steps(w, count, alpha=1.0, bound=2.0)
    half = 0.5 * math.log(2.0)                         # m = (ln 1 + ln 4) / 2 = ln 2
    assert torch.allclose(ell[:2], torch.tensor([-half, half], dtype=torch.float64))
    assert ell[2] == -2.0                              # coded but never seen: the coarsest step
    assert torch.allclose(step_oracle.oracle_log_steps(w * 1e6, count, 3.0, 0.5)[:2],
                          torch.tensor([-0.5, 0.5], dtype=torch.float64))   # clipped, and blind to the level of w

    e = {"x": torch.tensor([0.3, -1.2]), "mean": torch.zeros(2), "index": torch.tensor([40.0, 60.0]),
         "scale": torch.tensor(4.0), "anchor": torch.tensor([0, 1]), "flat": torch.tensor([0, 1])}
    h = {"feat": torch.tensor([1.0, 4.0], dtype=torch.float64) * 16.0}      # w = h / s² = [1, 4]
    saved = step_oracle.high_rate_saving_bits({"feat": e}, h, {"feat": ell[:2]})
    assert saved == pytest.approx(2 * 0.5 * math.log2(2.5 / 2.0))           # n · ½ log2(AM / GM)

    zero = torch.zeros(2)
    official = -gaussian_log_prob((e["x"] * 4.0).round(), indexed_gaussian_scale(e["index"].round())) / math.log(2.0)
    assert torch.equal(step_oracle.element_bits(e, zero), official)
    assert torch.allclose(step_oracle.requantised(e, zero), (e["x"] * 4.0).round() / 4.0)
    finer = step_oracle.requantised(e, torch.full((2,), math.log(4.0)))     # 4× finer steps stay within half a step
    assert ((finer - e["x"]).abs() <= 0.5 / 16.0 + 1e-6).all()


def test_step_lagrangian_spends_the_target_bits_and_refines_where_the_view_is_sensitive():
    """E025: per-unit tables of exact bits and modelled distortion; a sensitive anchor gets the finer step at the
    multiplier that spends the trained point's bits; offsets split per Gaussian slot."""
    import torch

    from gsclab.paths import ensure_cosa_importable
    from gsclab.probes import step_lagrangian, step_oracle

    ensure_cosa_importable()
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 40, generator=generator) * 2.0
    e = {"x": x.reshape(-1), "mean": torch.zeros(80), "index": torch.full((80,), 60.0), "scale": torch.tensor(1.0),
         "anchor": torch.arange(2).repeat_interleave(40), "flat": torch.arange(80)}
    h = {"feat": torch.cat([torch.full((40,), 100.0), torch.full((40,), 0.01)]).double()}
    table = step_lagrangian.tables({"feat": e}, h, "anchor", 10)
    unit, bits, distortion = table["feat"]
    assert bits.shape == distortion.shape == (2, len(step_lagrangian.GRID))
    assert (bits[:, 0] <= bits[:, -1]).all() and (distortion[:, 0] >= distortion[:, -1]).all()
    zero = step_lagrangian.GRID.index(0.0)
    target = float(bits[:, zero].sum())
    assert target == float(step_oracle.element_bits(e, torch.zeros(80)).double().sum())
    choice = step_lagrangian.choose(table, step_lagrangian.solve_mu(table, target))
    assert step_lagrangian.chosen_sum(table, choice, 1) <= target + 1e-6
    assert choice["feat"][0] > zero > choice["feat"][1]          # finer where sensitive, coarser elsewhere
    assert step_lagrangian.chosen_sum(table, choice, 2) < float(distortion[:, zero].sum())
    slots, count = step_lagrangian.units("offset", {"anchor": torch.tensor([0, 0, 0, 1]), "flat": torch.tensor([0, 2, 3, 31])}, "slot", 10)
    assert slots.tolist() == [0, 0, 1, 10] and count == 20


def test_step_sources_stream_levels_region_codes_and_cross_fitting():
    """E026: the stream-level Lagrangian refines the stream whose distortion costs more per bit, block codes are
    the quantised block means with their entropy as side bits, and cross-fitting recovers a linear signal."""
    import math

    import torch

    from gsclab.probes import step_sources

    fine = torch.tensor(step_sources.FINE, dtype=torch.float64)
    curves = {"a": (1000.0 * (fine + 1.0), 10.0 * torch.exp(-2.0 * fine)),
              "b": (1000.0 * (fine + 1.0), 1000.0 * torch.exp(-2.0 * fine))}
    target = 2000.0                                              # both at l = 0
    levels = step_sources.stream_levels(curves, target)
    spent = sum(float(curves[s][0][step_sources.FINE.index(l)]) for s, l in levels.items())
    assert spent <= target + 1e-9 and levels["b"] > 0.0 > levels["a"]

    half = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    count, seen = torch.ones(4, dtype=torch.float64), torch.ones(4, dtype=torch.bool)
    index = torch.tensor([0, 0, 1, 1])
    per_anchor, side = step_sources.region_codes(half, count, seen, index, 2, alpha=1.0)
    assert per_anchor.tolist() == [1.0, 1.0, -1.0, -1.0] and side == 2.0     # codes ±4 → 1 bit each

    generator = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(400, 3, generator=generator, dtype=torch.float64), torch.ones(400, 1, dtype=torch.float64)], 1)
    y = x @ torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64) + 0.01 * torch.randn(400, generator=generator, dtype=torch.float64)
    prediction, r2 = step_sources.cross_fitted(x, y, torch.ones(400, dtype=torch.bool))
    assert r2 > 0.99 and math.isclose(float(prediction.mean()), float(y.mean()), abs_tol=0.05)


def test_orbit_ar_bits_match_cosa_at_zero_and_a_fitted_scale_correction_saves_bits():
    """E027: with no correction the hard bits are COSA's eval bits; a correction fitted to a scale that depends on an
    earlier group's value saves bits on the held-out half."""
    import math

    import torch

    from gsclab.paths import ensure_cosa_importable
    from gsclab.probes import orbit_ar

    ensure_cosa_importable()
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    generator = torch.Generator().manual_seed(0)
    n = 4000
    earlier = torch.randn(n, 1, generator=generator)
    sigma = torch.exp(1.0 + 0.8 * earlier)                                   # scale driven by the earlier value
    residual = sigma * torch.randn(n, 2, generator=generator)
    index = torch.full((n, 2), 60.0)                                         # one scale for everyone
    official = -gaussian_log_prob(residual.round(), indexed_gaussian_scale(index.round())) / math.log(2.0)
    assert torch.equal(orbit_ar.bits(residual, index), official)
    train = torch.rand(n, generator=generator) < 0.5
    inputs = orbit_ar.standardise(earlier, train)
    _, new = orbit_ar.fit_group(inputs, residual, index, train, None, False, steps=300)
    assert float(new[~train].sum()) < 0.95 * float(official[~train].sum())


def test_orbit_ar_hard_objective_is_the_coded_bits_and_a_scale_fit_never_hurts_on_skewed_data():
    """E028: with integer scale indices and no correction, the fitting objective equals the coded bits; a scale-only
    correction fitted to it saves bits on the held-out half where symbols are mostly 0."""
    import torch

    from gsclab.paths import ensure_cosa_importable
    from gsclab.probes import orbit_ar, orbit_ar_hard

    ensure_cosa_importable()
    generator = torch.Generator().manual_seed(1)
    n = 4000
    earlier = torch.randn(n, 1, generator=generator)
    residual = torch.exp(-0.5 + 0.9 * earlier) * torch.randn(n, 2, generator=generator)   # mostly |r| < 0.5
    index = torch.full((n, 2), 40.0)
    zero = torch.zeros(n, 2)
    assert torch.allclose(orbit_ar_hard.hard_bits(residual, index, None, zero), orbit_ar.bits(residual, index))
    train = torch.rand(n, generator=generator) < 0.5
    _, new = orbit_ar_hard.fit_group(orbit_ar.standardise(earlier, train), residual, index, train, None, False, steps=300)
    assert float(new[~train].sum()) < 0.97 * float(orbit_ar.bits(residual, index)[~train].sum())


def test_gpuroom_fits_only_within_both_the_reservations_and_the_reported_use():
    from gsclab import gpuroom

    assert gpuroom.fits(13.6, 12.0, 2.7, 21.5)                  # two small runs reserved, room for a probe
    assert not gpuroom.fits(15.5 + 5.0, 14.0, 2.0, 21.5)        # bicycle + train reserved
    assert not gpuroom.fits(13.6, 19.5, 2.7, 21.5)              # the GPU reports more than the reservations


def test_e029_rules_average_runs_then_scenes_and_take_the_best_form(monkeypatch):
    from gsclab.analysis import reco_heldout as e029

    blocks = (8, 16, 32, 64, 128, 256)

    def fake(dataset, scene, lam, stream, pred, region, valid=True):
        names = ["stream"] + [f"{kind}({a})" for a in ("0.25", "0.5") for kind in ("w", "pred")] + \
                [f"region({b},{a})" for b in blocks for a in ("0.25", "0.5")]
        value = {"stream": stream, "pred(0.5)": pred, "pred(0.25)": pred - 0.01, "w(0.5)": pred + 0.01,
                 "w(0.25)": pred, "region(64,0.5)": region}
        return {"run": f"outputs/E023/{dataset}/{scene}/orbit_lmb{lam}_rotsteps_seed0", "total_bytes": 1e6,
                "validation": {"psnr": 30.0, "reported_psnr": 30.0 if valid else 30.1,
                               "streams": {s: {"model_bytes": 1.0, "actual_bytes": 1.0} for s in e029.STREAMS}},
                "uniform_slope_db_per_ln_size": 0.8, "prediction_r2": {s: 0.3 for s in e029.STREAMS},
                "variants": [{"name": n, "net_saving": value.get(n, region - 0.005), "d_psnr": 0.008, "side_bytes": 0.0}
                             for n in names]}

    def setup(savings, missing=(), invalid=()):
        def load(dataset, scene, lam):
            if (scene, lam) in missing:
                return None
            stream, pred, region = savings[dataset]
            k = e029.LAMBDAS[dataset].index(lam)
            # the three runs of a scene differ; their mean is the dataset's value
            return fake(dataset, scene, lam, stream, pred + (k - 1) * 0.004, region, valid=(scene, lam) not in invalid)
        monkeypatch.setattr(e029, "load", load)
        monkeypatch.setattr(e029, "retrained_slopes", lambda dataset, scene: {lam: 0.8 for lam in e029.LAMBDAS[dataset]})
        monkeypatch.setattr(e029, "room_report", lambda *args: None)
        monkeypatch.setattr(e029, "room_e029", lambda *args: None)
        return e029.table()

    text = setup({"mipnerf360": (0.005, 0.030, 0.020), "tandt": (0.005, 0.015, 0.010)})
    assert "G_stream = +0.50%、G_pred = +3.00%、G_region = +2.00%（region(64,0.5)） → Δ = +2.50% → **H29-M成立**" in text
    assert "Δ = +1.00% → **H29-T不成立**" in text
    assert "**H29-M成立** →" in text and "mipnerf360：予測の形" in text
    text = setup({"mipnerf360": (0.005, 0.010, 0.030), "tandt": (0.005, 0.015, 0.010)})
    assert "Δ = +2.50% → **H29-M成立**" in text and "mipnerf360：領域コードの形（region(64,0.5)）" in text
    text = setup({"mipnerf360": (0.005, 0.020, 0.010), "tandt": (0.005, 0.015, 0.010)})
    assert "**H29-M・H29-Tとも不成立**" in text
    text = setup({"mipnerf360": (0.005, 0.030, 0.020), "tandt": (0.005, 0.015, 0.010)}, missing={("truck", "0.016")})
    assert "H29-T：tandtの6 runが揃ってから" in text and "判定：両方のデータセットが揃ってから" in text
    assert "O3 26/27 run" in text
    text = setup({"mipnerf360": (0.005, 0.030, 0.020), "tandt": (0.005, 0.015, 0.010)}, invalid={("counter", "0.002")})
    assert "H29-M：再現の確認に通らないrunがある" in text and "判定：両方のデータセットが揃ってから" in text


def test_coder_rate_counts_the_bytes_the_rans_encoder_writes_and_the_gaussian_overcounts_the_far_tails():
    import torch

    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.entropy import IndexedGaussianCoder, gaussian_log_prob, indexed_gaussian_scale

    from gsclab.probes import step_oracle, step_sources
    from gsclab.probes.coder_rate import coder_element_bits, symbol_bits

    generator = torch.Generator().manual_seed(0)
    n, tails = 200_000, 500
    level = torch.randint(0, 128, (n,), generator=generator).float()
    sigma = indexed_gaussian_scale(level)
    symbols = (torch.randn(n, generator=generator) * sigma).round()
    symbols[:tails] = (30 * sigma[:tails] + 3).round() * torch.where(torch.arange(tails) % 2 == 0, 1.0, -1.0)
    blocks = 4
    stream = IndexedGaussianCoder(block_count=blocks).encode_symbols(
        symbols.to(torch.int16).numpy(), level.to(torch.int64).numpy().astype("uint16"))
    payload = len(stream) - 4 - 4 * blocks - 4 * blocks         # block count, lengths, rANS flush states
    coder = float(symbol_bits(symbols, level).double().sum()) / 8
    assert abs(coder / payload - 1) < 1e-3
    gaussian = float((-gaussian_log_prob(symbols, sigma) / math.log(2)).double().sum()) / 8
    assert gaussian > 1.05 * payload                            # the 500 symbols 30 sigma out

    # As elements: the coder's cost at l = 0; step_sources keeps the Gaussian unless asked (E026).
    e = {"x": symbols, "mean": torch.zeros(n), "scale": torch.tensor(1.0), "index": level}
    zero = torch.zeros(n)
    assert torch.equal(coder_element_bits(e, zero), symbol_bits(symbols, level))
    assert step_sources.stream_bits({"offset": e}, {"offset": zero}) == step_oracle.stream_bits({"offset": e}, {"offset": zero})
    assert step_sources.RATES["coder"] is coder_element_bits


def _rank_fixture(n=40, k=10, c=16, seed=0):
    import torch
    from types import SimpleNamespace

    torch.manual_seed(seed)
    mlp = lambda out: torch.nn.Sequential(torch.nn.Linear(c + 3, 16), torch.nn.ReLU(), torch.nn.Linear(16, out))
    pc = SimpleNamespace(rank_labels=True, _anchor_feat=torch.randn(n, c), get_anchor=torch.randn(n, 3),
                         _offset=torch.randn(n, k, 3), get_scaling=torch.rand(n, 6) + 0.1, spatial_lr_scale=1.0,
                         use_feat_bank=False, appearance_dim=0, add_opacity_dist=False, add_color_dist=False,
                         add_cov_dist=False, n_offsets=k, get_opacity_mlp=mlp(k), get_color_mlp=mlp(3 * k),
                         get_cov_mlp=mlp(7 * k), rotation_activation=torch.nn.functional.normalize)
    camera = SimpleNamespace(camera_center=torch.tensor([0.0, 0.0, 6.0]), uid=0)
    return pc, camera


def _rank_gaussian_set(outputs):
    """The rendered Gaussians as rows sorted by position (order-free comparison)."""
    import torch

    import numpy as np

    rows = torch.cat([o.reshape(o.shape[0], -1) for o in outputs], 1)
    order = np.lexsort((rows[:, 2].numpy(), rows[:, 1].numpy(), rows[:, 0].numpy()))
    return rows[torch.from_numpy(order)]


def test_rank_labels_order_offsets_along_the_direction_with_ties_in_slot_order():
    import torch

    from gsclab.models.rank_labels import by_rank, direction, offset_rank, relabelled_share

    u = direction(torch.zeros(3))
    offsets = torch.stack([3.0 * u, 1.0 * u, 2.0 * u])[None]                       # keys 3, 1, 2
    assert offset_rank(offsets, torch.ones(1, 6)).tolist() == [[2, 0, 1]]
    assert offset_rank(torch.zeros(2, 10, 3), torch.ones(2, 6)).tolist() == [list(range(10))] * 2
    assert relabelled_share(torch.zeros(2, 10, 3), torch.ones(2, 6)) == 0.0
    # a positive per-axis scaling of the offsets with the inverse scaling keeps the displacement, hence the rank
    o, s = torch.randn(5, 10, 3), torch.rand(5, 3) + 0.1
    assert torch.equal(offset_rank(o, s), offset_rank(o * s[:, None], torch.ones(5, 3)))
    rows = torch.arange(6.0).reshape(1, 6)                                         # K = 3 rows of width 2
    assert by_rank(rows, torch.tensor([[2, 0, 1]]), 2).tolist() == [[4.0, 5.0], [0.0, 1.0], [2.0, 3.0]]


def test_rank_renderer_is_official_for_sorted_offsets_and_renders_a_set():
    import torch

    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import scaffold_rank
    from gsclab.models.rank_labels import offset_rank

    pc, camera = _rank_fixture()
    with torch.no_grad():
        # offsets already in rank order: the rank renderer is the official one, output for output
        rank = offset_rank(pc._offset, pc.get_scaling)
        sorted_offsets = torch.empty_like(pc._offset).scatter_(1, rank[:, :, None].expand_as(pc._offset), pc._offset)
        pc._offset = sorted_offsets
        assert torch.equal(offset_rank(pc._offset, pc.get_scaling), torch.arange(10).expand(pc._offset.shape[0], 10))
        ours = scaffold_rank.generate_neural_gaussians(camera, pc, is_training=True)
        official = scaffold_rank._official_generate(camera, pc, is_training=True)
        for a, b in zip(ours, official):
            assert torch.equal(a, b)
        # permuting every anchor's slots renders the same set of Gaussians; the official renderer does not
        perm = torch.stack([torch.randperm(10) for _ in range(pc._offset.shape[0])])
        before = _rank_gaussian_set(scaffold_rank.generate_neural_gaussians(camera, pc))
        official_before = _rank_gaussian_set(scaffold_rank._official_generate(camera, pc))
        pc._offset = pc._offset.gather(1, perm[:, :, None].expand_as(pc._offset))
        after = _rank_gaussian_set(scaffold_rank.generate_neural_gaussians(camera, pc))
        official_after = _rank_gaussian_set(scaffold_rank._official_generate(camera, pc))
        assert before.shape == after.shape and torch.allclose(before, after)
        assert official_before.shape != official_after.shape or not torch.allclose(official_before, official_after)


def test_gpuroom_counts_the_reservations_of_live_long_jobs_only(tmp_path):
    import os
    import subprocess

    from gsclab import gpuroom

    dead = subprocess.Popen(["true"])
    dead.wait()
    (tmp_path / "live.json").write_text(json.dumps({"pid": os.getpid(), "gb": 3.0}))
    (tmp_path / "dead.json").write_text(json.dumps({"pid": dead.pid, "gb": 8.0}))
    (tmp_path / "broken.json").write_text("{")
    assert gpuroom.external(tmp_path) == 3.0
    assert gpuroom.external(tmp_path / "missing") == 0.0


def test_gpuroom_asks_the_card_only_when_the_reservations_leave_room(tmp_path, monkeypatch):
    import os

    from gsclab import gpuroom

    calls = []
    monkeypatch.setattr(gpuroom, "gpu_memory", lambda: (calls.append(1), 12.5)[1])
    monkeypatch.setattr(gpuroom, "running_queues", lambda: {})
    monkeypatch.setattr(gpuroom, "reserved", lambda jobs: 0.0)
    room = tmp_path / "res"
    room.mkdir()
    (room / "long.json").write_text(json.dumps({"pid": os.getpid(), "gb": 20.5}))
    ask = lambda need: gpuroom.main(["--jobs", str(tmp_path / "none"), "--need", str(need), "--reservations", str(room),
                                     "--order", str(tmp_path / "none")])
    assert ask(4) == 1 and len(calls) == 1                      # refused by the reservations; nothing on file yet
    assert ask(4) == 1 and ask(9) == 1 and len(calls) == 1      # refused again: the value on file is enough
    assert ask(1) == 0 and len(calls) == 2                      # room: read now
    last = json.loads((room / gpuroom.USED_NAME).read_text())
    assert last["used"] == 12.5
    (room / gpuroom.USED_NAME).write_text(json.dumps({"at": last["at"] - gpuroom.USED_AGE_S - 1, "used": 3.0}))
    assert ask(4) == 1 and len(calls) == 3                      # the value on file is too old
    (room / gpuroom.USED_NAME).write_text("{")
    assert ask(4) == 1 and len(calls) == 4                      # and a broken file is read again
    assert set(gpuroom.live_reservations(room)) == {"long"}     # the file on use is no reservation
    lines = (room / gpuroom.DECISIONS_NAME).read_text().splitlines()
    assert len(lines) == 6 and all(" used 12.5 " in line for line in lines)
    # a reservation that ends between the count and the lock: no grant on a value read for another check
    assert gpuroom.decide(None, 4.0, 20.5, 12.5, 21.5, room, [], {}, 5.0, pool=-10.0, fresh=False) == (False, {})
    assert gpuroom.decide(None, 4.0, 20.5, 12.5, 21.5, room, [], {}, 5.0, pool=-10.0) == (True, {})


def test_memory_in_use_is_read_from_the_host_and_from_nvidia_smi_only_without_it(monkeypatch):
    from types import SimpleNamespace

    from gsclab import pool, wddm

    launches = []
    monkeypatch.setattr(pool.subprocess, "run", lambda args, **_: (launches.append(args), SimpleNamespace(stdout="2048\n"))[1])

    class Host:
        own, resident = 1, 17.25

        def segment(self, i):
            assert i == self.own
            return {"limit": 23.6, "resident": self.resident}

    monkeypatch.setattr(wddm, "Card", Host)
    assert pool.gpu_memory() == 17.25 and not launches
    assert pool.gpu_state()[0] == 17.25 and len(launches) == 1 and "--query-compute-apps=pid" in launches[0]
    for nonsense in (0.0, 99.0):                                 # nothing in use, or more than the card has
        monkeypatch.setattr(Host, "resident", nonsense)
        assert wddm.in_use() is None and pool.gpu_memory() == 2.0

    def refused():
        raise OSError("libdxcore.so: cannot open shared object file")

    monkeypatch.setattr(wddm, "Card", refused)
    assert wddm.in_use() is None and pool.gpu_memory() == 2.0 and len(launches) == 4


def test_the_driver_is_asked_again_when_it_does_not_answer_in_time(monkeypatch):
    """gsclab.wddm: STATUS_TIMEOUT is no refusal (a guard ended on one, 2026-12-27 08:26); the question is asked up to four times."""
    from gsclab import wddm

    monkeypatch.setattr(wddm.time, "sleep", lambda s: None)
    card = wddm.Card.__new__(wddm.Card)
    late, refused = wddm.TIMEOUT, 0xC0000022
    for answers, error, times in (([0], None, 1), ([late, late, 0], None, 3), ([late] * 9, "0x102", 4), ([refused], "0xc0000022", 1), ([late, refused], "0xc0000022", 2)):
        left, question = list(answers), wddm.Statistics()
        if error is None:
            assert card._asked(lambda q: left.pop(0), question) is question
        else:
            with pytest.raises(OSError, match=error):
                card._asked(lambda q: left.pop(0), question)
        assert len(answers) - len(left) == times


def test_gpuroom_serves_queues_in_their_order_while_others_wait_or_are_between_jobs(tmp_path):
    import os

    from gsclab import gpuroom

    me = os.getpid()
    (tmp_path / "e041.json").write_text(json.dumps({"pid": me, "gb": 6.0}))       # running
    (tmp_path / "e042.json").write_text(json.dumps({"pid": me, "gb": 9.0}))
    ranking = ["e033", "e042", "e041", "e037"]
    running = {"e033": 50.0, "e037": 60.0, "e041": 10.0, "e042": 20.0}
    held = gpuroom.external(tmp_path)                                               # 15 GB
    # no order: the budget alone decides (as before)
    assert gpuroom.decide("e037", 6.0, held, 10.0, 21.5, tmp_path, [], running, 1000.0) == (True, {})
    # e033 (first) is waiting for 9.6 GB: e037 (later) may not take the room it would need
    assert not gpuroom.decide("e033", 9.6, held, 10.0, 21.5, tmp_path, ranking, running, 1000.0)[0]
    ok, ahead = gpuroom.decide("e037", 6.0, held, 10.0, 21.5, tmp_path, ranking, running, 1010.0)
    assert not ok and ahead == {"e033": 9.6}
    assert gpuroom.decide(None, 1.0, held, 10.0, 21.5, tmp_path, ranking, running, 1020.0) == (True, {})  # a probe
    # e033 gets its room once e042 is gone; it is then between two jobs (granted since its script started)
    (tmp_path / "e042.json").unlink()
    assert gpuroom.decide("e033", 9.6, 6.0, 5.0, 21.5, tmp_path, ranking, running, 1100.0) == (True, {})
    ok, ahead = gpuroom.decide("e037", 6.0, 6.0, 5.0, 21.5, tmp_path, ranking, running, 1200.0)
    assert not ok and ahead == {"e033": 9.6}                       # 6 + 6 + 9.6 > 21.5: e033 would not fit
    assert gpuroom.decide("e037", 5.0, 6.0, 5.0, 21.5, tmp_path, ranking, running, 1210.0)[0]   # it still fits
    # a refusal older than ten minutes is no longer a claim; a grant before the script (re)started is none
    (tmp_path / "e033.json").write_text(json.dumps({"pid": me, "gb": 9.6}))
    assert gpuroom.decide("e033", 1.0, 15.6, 5.0, 21.5, tmp_path, ranking, running, 1300.0)[0] is True
    (tmp_path / "e033.json").unlink()
    assert not gpuroom.decide("e042", 15.0, 6.0, 5.0, 21.5, tmp_path, ranking, running, 1400.0)[0]
    assert gpuroom.decide("e037", 6.0, 6.0, 5.0, 21.5, tmp_path, ranking, {**running, "e033": 1350.0,
                                                                            "e042": 1500.0}, 1500.0)[0] is False
    assert gpuroom.decide("e037", 6.0, 6.0, 5.0, 21.5, tmp_path, ranking, {**running, "e033": 1350.0},
                          1400.0 + gpuroom.WAITING_S + 1)[0]
    # names and the order file
    (tmp_path / "order.txt").write_text("# first served first\nE033\n\ne042  # form 3\n")
    assert gpuroom.order(tmp_path / "order.txt") == ["e033", "e042"] and gpuroom.order(tmp_path / "none") == []
    assert gpuroom.caller_queue(1) is None and gpuroom.QUEUE_SCRIPT.search("bash scripts/train/queue_E037.sh")
    # a part of an experiment is a queue of its own (one letter after the number); helpers are not queues
    assert gpuroom.QUEUE_SCRIPT.search("bash scripts/train/queue_E043a.sh").group(1) == "E043a"
    assert not gpuroom.QUEUE_SCRIPT.search("bash scripts/train/queue_E013_helper.sh")
    # an analysis queue (probes one after another, scripts/analysis) takes its turn like the training queues
    assert gpuroom.QUEUE_SCRIPT.search("bash scripts/analysis/queue_E050.sh").group(1) == "E050"
    assert not gpuroom.QUEUE_SCRIPT.search("bash scripts/other/queue_E050.sh")
    # a queue that waits for something other than the GPU (another queue's runs) drops its claim
    assert gpuroom.decide("e033", 9.6, 6.0, 5.0, 21.5, tmp_path, ranking, running, 2100.0)[0]   # between two jobs
    assert not gpuroom.decide("e037", 6.0, 6.0, 5.0, 21.5, tmp_path, ranking, running, 2110.0)[0]
    gpuroom.idle("e033", tmp_path)
    assert gpuroom.decide("e037", 6.0, 6.0, 5.0, 21.5, tmp_path, ranking, running, 2120.0) == (True, {})


def test_gpuroom_counts_a_reservation_written_after_the_first_count_once(tmp_path):
    import os

    from gsclab import gpuroom

    me = os.getpid()
    ranking = ["e045", "e043a", "e039", "e047a"]
    running = {"e043a": 10.0, "e039": 10.0, "e047a": 10.0}
    # e043a and e039 are granted room (their claims); then e039 writes its reservation
    assert gpuroom.decide("e043a", 7.8, 0.0, 0.0, 21.5, tmp_path, ranking, running, 20.0)[0]
    assert gpuroom.decide("e039", 7.8, 0.0, 0.0, 21.5, tmp_path, ranking, running, 21.0)[0]
    (tmp_path / "e039.json").write_text(json.dumps({"pid": me, "gb": 7.8}))
    # e047a counted the files before e039's existed (held 0); recounted under the lock, e039 is held once
    ok, ahead = gpuroom.decide("e047a", 7.0, 0.0, 0.0, 21.5, tmp_path, ranking, running, 22.0, pool=0.0)
    assert not ok and ahead == {"e043a": 7.8}                     # 7.8 + 7.0 + 7.8 > 21.5
    # a caller that passes no pool keeps its own count (before 2026-11-25 main did, and e039 was counted nowhere)
    assert gpuroom.decide("e047a", 7.0, 0.0, 0.0, 21.5, tmp_path, ranking, running, 23.0)[0]
    # the pool's own jobs are added to the files
    assert not gpuroom.decide("e043a", 7.8, 0.0, 0.0, 21.5, tmp_path, ranking, running, 24.0, pool=7.0)[0]


def test_gpuroom_keeps_a_queue_s_job_claim_while_it_runs_a_probe_between_two_jobs(tmp_path):
    import os

    from gsclab import gpuroom

    me = os.getpid()
    ranking = ["e047b", "e049", "e052", "e037"]
    running = {"e047b": 10.0, "e049": 10.0, "e052": 10.0, "e037": 10.0}
    (tmp_path / "e047b.json").write_text(json.dumps({"pid": me, "gb": 9.6}))           # a job ranked first
    # e049 is granted 9.0 GB for a run, then (the run over) 1.5 GB for a probe, and holds the probe's reservation
    assert gpuroom.decide("e049", 9.0, 0.0, 5.0, 21.5, tmp_path, ranking, running, 100.0, pool=0.0)[0]
    assert gpuroom.decide("e049", 1.5, 0.0, 5.0, 21.5, tmp_path, ranking, running, 200.0, pool=0.0)[0]
    (tmp_path / "e049.json").write_text(json.dumps({"pid": me, "gb": 1.5}))
    # e052 (after e049) fits beside the probe (9.6 + 1.5 + 7.8 = 18.9) but would leave e049's next run no room
    ok, ahead = gpuroom.decide("e052", 7.8, 0.0, 5.0, 21.5, tmp_path, ranking, running, 210.0, pool=0.0)
    assert not ok and ahead == {"e049": 7.5}
    # after the probe, e049 claims its run's room, not the probe's (its last grant)
    (tmp_path / "e049.json").unlink()
    ok, ahead = gpuroom.decide("e052", 7.8, 0.0, 5.0, 21.5, tmp_path, ranking, running, 220.0, pool=0.0)
    assert not ok and ahead == {"e049": 9.0}
    # a queue ranked before e049 is not held back by it; a smaller job of e049 keeps the largest room as its claim
    assert gpuroom.decide("e047b", 1.5, 0.0, 5.0, 21.5, tmp_path, ranking, running, 230.0, pool=0.0)[0]
    assert gpuroom.decide("e049", 7.8, 0.0, 5.0, 21.5, tmp_path, ranking, running, 240.0, pool=0.0)[0]
    assert json.loads((tmp_path / gpuroom.STATE_NAME).read_text())["largest"]["e049"] == [100.0, 9.0]
    # a reservation as large as the largest grant claims nothing more (e052, refused at 220, still waits)
    (tmp_path / "e049.json").write_text(json.dumps({"pid": me, "gb": 9.0}))
    assert gpuroom.claims(json.loads((tmp_path / gpuroom.STATE_NAME).read_text()),
                          gpuroom.live_reservations(tmp_path), running, 250.0) == {"e052": 7.8}
    (tmp_path / "e049.json").unlink()
    # grants before the queue's script (re)started claim nothing; neither does a queue that declared itself idle
    assert gpuroom.decide("e052", 7.8, 0.0, 5.0, 21.5, tmp_path, ranking, {**running, "e049": 300.0}, 300.0,
                          pool=0.0) == (True, {})
    assert not gpuroom.decide("e037", 4.0, 0.0, 5.0, 21.5, tmp_path, ranking, running, 310.0, pool=0.0)[0]
    gpuroom.idle("e049", tmp_path)
    gpuroom.idle("e052", tmp_path)
    assert gpuroom.decide("e037", 4.0, 0.0, 5.0, 21.5, tmp_path, ranking, running, 320.0, pool=0.0) == (True, {})
    # a state written before the largest grant was recorded falls back on the last grant
    state = {"granted": {"e049": [400.0, 9.6]}}
    assert gpuroom.claims(state, {"e049": 1.5}, running, 410.0) == {"e049": 8.1}
    assert gpuroom.claims(state, {}, running, 410.0) == {"e049": 9.6}


def test_reseed_repeats_a_finished_run_with_only_its_seed_changed(tmp_path):
    from gsclab import reseed

    source = tmp_path / "E041" / "shared_prior_lmb0.002_ol_d128_pd6_seed0"
    source.mkdir(parents=True)
    overrides = ["data.source_path=/d/counter", "data.scaffold_model=/s/iteration_15000", "train.lambda_rate=0.002",
                 "model.orbit_linear=true", "model.shared_prior=/p/shared_prior.pt", "train.seed=0",
                 f"data.model_path={source}"]
    (source / "launch.json").write_text(json.dumps({
        "exp": "E041", "name": "mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed0",
        "module": "gsclab.models.cosa_shared_prior", "config": "config/codec30k_mipnerf360.yaml",
        "overrides": overrides, "tags": ["cosa-shared_prior", "mipnerf360", "counter", "lmb0.002"],
        "job_type": "codec", "float_codec": True, "no_ledger": False}))
    output = tmp_path / "E043" / "shared_prior_lmb0.002_ol_d128_pd6_seed1"
    with pytest.raises(ValueError, match="not finished"):
        reseed.command(source, 1, "E043", output)
    (source / "results.json").write_text("{}")
    cmd = reseed.command(source, 1, "E043", output)
    split = cmd.index("--")
    head, tail = cmd[:split], cmd[split + 1:]
    assert tail == [o.replace("train.seed=0", "train.seed=1") for o in overrides[:-1]]     # nothing else changes
    option = lambda name: head[head.index(name) + 1]
    assert option("--exp") == "E043" and option("--output") == str(output)
    assert option("--name") == "mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed1"
    assert option("--module") == "gsclab.models.cosa_shared_prior" and option("--job-type") == "codec"
    assert option("--tags").endswith(",seed1") and "--float-codec" in head and "--no-ledger" not in head


def _orbit_rank_model(n=64, **switches):
    import torch

    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models.cosa_orbit_rank import CompressedGaussianModel, ModelConfig

    torch.manual_seed(0)
    flags = dict(rank_renderer=True, rank_canonical_order=True, orbit_rotation=True, orbit_channel_steps=True)
    model = CompressedGaussianModel(ModelConfig(**{**flags, **switches})).cuda().eval()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    model.set_anchor(torch.randn(n, 3, device="cuda"))
    model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda"))
    model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda"))
    model.offset_mask_logits = torch.nn.Parameter(torch.randn(n, k, device="cuda"))
    model.hard_offset_mask = torch.rand(n, k, device="cuda") > 0.4
    model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.1 - 3)
    model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.1 - 3)
    model.distance_scale = 1.0
    with torch.no_grad():
        model.mlp_opacity[2].bias.fill_(2.0)         # most Gaussians selected (opacity > 0)
    return model


def _orbit_rank_set(model, official=False):
    import torch
    from types import SimpleNamespace

    from gsclab.models import cosa_orbit_rank

    camera = SimpleNamespace(camera_center=torch.tensor([5.0, 1.0, 2.0], device="cuda"))
    generate = cosa_orbit_rank._official_generate if official else cosa_orbit_rank.generate_neural_gaussians
    with torch.no_grad():
        out = torch.cat(generate(camera, model), 1)
    return out[torch.argsort(out[:, 0])]


def test_orbit_rank_renderer_is_official_in_rank_order_and_renders_the_set_of_active_offsets():
    import torch

    from gsclab.models.rank_labels import active_rank

    model = _orbit_rank_model()
    with torch.no_grad():
        # all active and already in rank order: identical to the official renderer
        model.hard_offset_mask = torch.ones_like(model.hard_offset_mask)
        rank = active_rank(model.offset, model.log_position_scaling.exp(), model.hard_offset_mask)
        model.offset.data = torch.empty_like(model.offset).scatter_(1, rank[:, :, None].expand_as(model.offset), model.offset)
        assert torch.equal(_orbit_rank_set(model), _orbit_rank_set(model, official=True))
    # some slots off: permuting every anchor's slots (offsets with their masks) renders the same Gaussians
    model = _orbit_rank_model()
    before = _orbit_rank_set(model)
    assert before.shape[0] > 100
    perm = torch.argsort(torch.rand(model.offset.shape[:2], device="cuda"), dim=1)
    with torch.no_grad():
        model.offset.data = torch.gather(model.offset.data, 1, perm[:, :, None].expand_as(model.offset))
        model.hard_offset_mask = torch.gather(model.hard_offset_mask, 1, perm)
    assert torch.allclose(_orbit_rank_set(model), before, atol=1e-5)
    official = _orbit_rank_set(model, official=True)
    assert official.shape != before.shape or not torch.allclose(official, before, atol=1e-5)
    # canonical order: active offsets first in rank order (a prefix mask), same rendering
    model.canonicalize_slots()
    mask = model.hard_offset_mask
    assert torch.equal(mask, torch.arange(mask.shape[1], device="cuda")[None, :] < mask.sum(1, keepdim=True))
    rank = active_rank(model.offset, model.log_position_scaling.exp(), mask)
    assert torch.equal(rank, torch.arange(mask.shape[1], device="cuda").expand_as(rank))
    assert torch.allclose(_orbit_rank_set(model), before, atol=1e-5)


def test_orbit_rank_switches_off_is_orbit_t():
    import torch

    model = _orbit_rank_model(rank_renderer=False, rank_canonical_order=False)
    assert torch.equal(_orbit_rank_set(model), _orbit_rank_set(model, official=True))


def test_reco_steps2_switches_off_are_reco_s_bit_for_bit():
    import torch

    streams = ["offset", "gaussian_scaling", "feat"]
    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    old = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_steps", reco_step_streams=streams, **orbit)
    new = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_steps2", reco_step_streams=streams, **orbit)
    with torch.no_grad():
        for p in old.reco_step_head.parameters():
            p.normal_(0, 0.5)
        new.load_state_dict(old.state_dict())
    old.eval(), new.eval()
    with torch.no_grad():
        assert old.compress() == new.compress()
        assert torch.equal(old._reco_log_steps, new._reco_log_steps)


def test_reco_steps2_zero_mean_detach_and_decoder_inputs_roundtrip():
    import torch
    from scaffold_codec.config import TrainConfig

    from gsclab.models.cosa_reco_steps2 import CompressedGaussianModel

    streams = ["offset", "gaussian_scaling", "feat"]
    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    # detach: the head's output carries no gradient into the context it reads
    model = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_steps2", reco_step_streams=streams,
                                              reco_step_detach=True, **orbit)
    fused = torch.randn(model.anchor.shape[0], model.cfg.anchor_context_channels, device="cuda", requires_grad=True)
    out = model.reco_head_log_steps(fused)
    assert torch.autograd.grad(out.sum(), fused, allow_unused=True)[0] is None
    # decoder inputs + zero mean: the decoder derives the same steps; attributes within half a per-anchor step
    model = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_steps2", reco_step_streams=streams,
                                              reco_step_zero_mean=True, reco_step_inputs="decoder", **orbit)
    assert model.reco_step_head[0].in_features == model.cfg.anchor_context_channels + 2
    with torch.no_grad():
        for p in model.reco_step_head.parameters():
            p.normal_(0, 0.5)
        model.orbit_generator.normal_(0, 0.3)
        model.orbit_log_channel_scale.normal_(0, 0.4)
        model.log_offset_coding_scale.fill_(3.0)
        model.log_gaussian_scaling_coding_scale.fill_(3.0)
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
        log_steps = model._reco_log_steps.clone()
        assert log_steps.mean(0).abs().max() < 1e-5 and log_steps.std(0).min() > 0.05
        y, s = model.coded_feature()
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        folded = y * (s / s0)
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    assert torch.allclose(decoded._reco_log_steps, log_steps, atol=1e-6)
    g, col, tol = log_steps.exp(), model.reco_step_columns, 1e-4
    assert ((decoded.anchor_feat - folded).abs() <= 0.5 / (s0 * g[:, col["feat"], None]) + tol).all()
    s_gs = model.log_gaussian_scaling_coding_scale.exp() + 1e-8
    assert ((decoded.log_gaussian_scaling - model.log_gaussian_scaling).abs()
            <= 0.5 / (s_gs * g[:, col["gaussian_scaling"], None]) + tol).all()
    s_off = model.log_offset_coding_scale.exp() + 1e-8
    active = model.hard_offset_mask[:, :, None].expand_as(model.offset)
    bound = (0.5 / (s_off * g[:, col["offset"], None, None])).expand_as(model.offset)
    assert ((decoded.offset - model.offset).abs()[active] <= bound[active] + tol).all()
    # training: the rate and the attribute noise use the same (zero-mean) steps
    model.train_cfg = TrainConfig()
    model.train()
    rate, noise = model(1)
    g = model._reco_log_steps.exp()
    assert torch.isfinite(rate.feat_bits) and rate.feat_bits.requires_grad
    assert (noise[0] * g[:, col["feat"], None]).abs().max() <= 0.5 + 1e-6
    assert model._reco_log_steps.mean(0).abs().max() < 1e-5


def _reco_regions_model(**cfg):
    model = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_regions", **cfg)
    if model.reco_steps_active:
        model.initialize_codes()
    return model


def test_reco_regions_off_is_orbit_t_bit_for_bit():
    import torch

    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_gl", **orbit)
    off = _reco_regions_model(**orbit)
    assert not off.reco_steps_active and off.footer_streams == ()
    with torch.no_grad():
        off.load_state_dict(base.state_dict(), strict=False)
    base.eval(), off.eval()
    with torch.no_grad():
        assert base.compress() == off.compress()


def test_reco_regions_roundtrip_codes_zero_mean_steps_and_ledger():
    import torch
    from gsclab.bitstream import components, ledger

    from gsclab.models.cosa_reco_regions import CompressedGaussianModel

    streams = ["offset", "gaussian_scaling", "feat"]
    model = _reco_regions_model(reco_step_streams=streams, reco_step_block=8, orbit_rotation=True, orbit_channel_steps=True)
    assert not hasattr(model, "reco_step_head") and len(model.reco_step_keys) > 10
    with torch.no_grad():
        model.reco_step_codes.normal_(0, 0.6)
        model.orbit_generator.normal_(0, 0.3)
        model.orbit_log_channel_scale.normal_(0, 0.4)
        model.log_offset_coding_scale.fill_(3.0)
        model.log_gaussian_scaling_coding_scale.fill_(3.0)
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
        log_steps = model._reco_log_steps.clone()
        assert log_steps.mean(0).abs().max() < 1e-5 and log_steps.std(0).min() > 0.2
        y, s = model.coded_feature()
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        folded = y * (s / s0)
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    q = model.code_scale
    assert torch.equal(decoded.reco_step_keys, model.reco_step_keys)
    assert torch.allclose(decoded.reco_step_codes, torch.round(model.reco_step_codes * q) / q)
    assert torch.allclose(decoded._reco_log_steps, log_steps, atol=1e-6)
    g, col, tol = log_steps.exp(), model.reco_step_columns, 1e-4
    assert ((decoded.anchor_feat - folded).abs() <= 0.5 / (s0 * g[:, col["feat"], None]) + tol).all()
    s_off = model.log_offset_coding_scale.exp() + 1e-8
    active = model.hard_offset_mask[:, :, None].expand_as(model.offset)
    bound = (0.5 / (s_off * g[:, col["offset"], None, None])).expand_as(model.offset)
    assert ((decoded.offset - model.offset).abs()[active] <= bound[active] + tol).all()
    parts = ledger(bitstream, decoded)
    assert parts["reco_codes"] > 0 and sum(components(parts).values()) == len(bitstream)


def test_reco_regions_training_charges_the_codes_and_shares_the_noise():
    import torch
    from scaffold_codec.config import TrainConfig

    streams = ["offset", "gaussian_scaling", "feat"]
    model = _reco_regions_model(reco_step_streams=streams, reco_step_block=8)
    model.train_cfg = TrainConfig()
    with torch.no_grad():
        model.reco_step_codes.normal_(0, 0.6)
    model.train()
    rate, noise = model(1)
    g = model._reco_log_steps.exp()
    col = model.reco_step_columns
    assert (noise[0] * g[:, col["feat"], None]).abs().max() <= 0.5 + 1e-6       # the same steps as the rate
    assert float(model._reco_code_bits.detach()) > 0
    # COSA's order: the rate is backpropagated first, then the distortion through the attribute noise
    (rate.anchor_latent_bits + rate.feat_bits + rate.offset_bits + rate.gaussian_scaling_bits).backward()
    assert model.reco_step_codes.grad is not None and model.reco_step_codes.grad.abs().sum() > 0
    rate_grad = model.reco_step_codes.grad.clone()
    sum(n.square().sum() for n in noise if n is not None and n.requires_grad).backward()
    assert not torch.equal(model.reco_step_codes.grad, rate_grad)          # the distortion reaches the codes too


def test_orbit_dict_off_is_orbit_t_and_on_round_trips_with_the_dictionary_context():
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models.cosa_orbit_dict import CompressedGaussianModel

    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_gl", **orbit)
    off = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_dict", **orbit)
    with torch.no_grad():
        off.load_state_dict(base.state_dict())
    base.eval(), off.eval()
    with torch.no_grad():
        assert base.compress() == off.compress()
    # on: the dictionary changes the attribute priors; the decoder rebuilds the same context and attributes
    model = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_dict", dict_entries=16, **orbit)
    with torch.no_grad():
        for p in model.dict_ffn.parameters():
            p.normal_(0, 0.3)
        model.orbit_generator.normal_(0, 0.3)
    model.eval()
    with torch.no_grad():
        context = model.construct_anchor_context()[0]
        attention = model.dict_last_attention
        assert torch.allclose(attention.sum(1), torch.ones(len(attention), device="cuda"))
        last = model.dict_ffn[-1]
        saved = [last.weight.clone(), last.bias.clone()]
        last.weight.zero_(), last.bias.zero_()
        plain = model.construct_anchor_context()[0]                 # the same pass without the dictionary's output
        last.weight.copy_(saved[0]), last.bias.copy_(saved[1])
        assert (context - plain).abs().max() > 1e-3
        bitstream = model.compress()
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    s_gs = model.log_gaussian_scaling_coding_scale.exp() + 1e-8
    assert ((decoded.log_gaussian_scaling - model.log_gaussian_scaling).abs() <= 0.5 / s_gs + 1e-4).all()
    s_off = model.log_offset_coding_scale.exp() + 1e-8
    active = model.hard_offset_mask[:, :, None].expand_as(model.offset)
    assert ((decoded.offset - model.offset).abs()[active] <= 0.5 / s_off + 1e-4).all()
    parts = ledger(bitstream, decoded)
    assert sum(components(parts).values()) == len(bitstream)
    n_dict = sum(p.numel() for n, p in model.named_parameters() if n.startswith("dict_"))
    assert parts["entropy_model"] - ledger(base.compress(), base)["entropy_model"] == 2 * n_dict   # sent in fp16


def _float_model_with_random_state(module, n=300, seed=0, **cfg):
    """A float-codec model (official or a gsclab variant without Orbit) with a random scene, as in the Orbit tests."""
    import importlib
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.space_filling_curves import morton_encode_magicbits
    if module == "official":
        from scaffold_codec.config import ModelConfig
        from scaffold_codec.model import CompressedGaussianModel
    else:
        variant = importlib.import_module(module)
        CompressedGaussianModel, ModelConfig = variant.CompressedGaussianModel, variant.ModelConfig
    torch.manual_seed(seed)
    model = CompressedGaussianModel(ModelConfig(**cfg)).cuda()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    torch.manual_seed(seed + 1000)
    flat = torch.randperm(40 ** 3)[:n].cuda()
    coords = torch.stack((flat // 1600, (flat // 40) % 40, flat % 40), 1).to(torch.int32)
    coords = coords[torch.argsort(morton_encode_magicbits(coords, inverse=True))].contiguous()
    with torch.no_grad():
        model.origin = torch.zeros(3, dtype=torch.int32, device="cuda")
        model.coord_shape = coords.amax(0) + 1
        model.anchor_coords = coords
        model.set_anchor(coords.float() * model.anchor_grid_size)
        model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda"))
        model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda") * 0.3)
        model.offset_mask_logits = torch.nn.Parameter(torch.ones(n, k, device="cuda"))
        model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.2 - 3)
        model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.2 - 3)
        model.anchor_latents = torch.nn.Parameter(torch.randn(n, model.cfg.anchor_latent_channels, device="cuda"))
        model.initialize_anchor_buffers()
        model.anchor_coord_bitstream = model.encode_anchor_coord()
        model.hard_offset_mask = torch.rand(n, k, device="cuda") < 0.6
        model.log_feat_coding_scale.fill_(2.0)
    return model


def test_shared_render_set_saves_loads_by_fingerprint_and_installs_frozen(tmp_path):
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import shared_render
    from gsclab.models.cosa_shared import CompressedGaussianModel, ModelConfig

    model = CompressedGaussianModel(ModelConfig())
    spec = shared_render.spec_of(model)
    assert spec == {"feat": 32, "n_offsets": 10, "opacity_dist": model.cfg.add_opacity_dist,
                    "cov_dist": model.cfg.add_cov_dist, "color_dist": model.cfg.add_color_dist, "appearance_dim": 0}
    mlps = shared_render.build(spec, 48, seed=3)
    assert shared_render.fingerprint(mlps) == shared_render.fingerprint(shared_render.build(spec, 48, seed=3))
    assert shared_render.fingerprint(mlps) != shared_render.fingerprint(shared_render.build(spec, 48, seed=4))
    shared_render.save(tmp_path / "set.pt", mlps, spec, meta={"scenes": ["a"]})
    loaded, payload = shared_render.load(tmp_path / "set.pt", device="cpu")
    assert payload["hidden"] == 48 and payload["meta"] == {"scenes": ["a"]}
    assert shared_render.fingerprint(loaded) == shared_render.fingerprint(mlps)
    shared_render.install(model, loaded, freeze=True)
    assert model.mlp_cov[0].out_features == 48 and shared_render.frozen(model)
    assert model.mlp_opacity is loaded["opacity"]                 # the objects themselves (shared between models)
    wrong = shared_render.build({**spec, "feat": 16}, 32)
    try:
        shared_render.install(model, wrong, freeze=True)
        raise AssertionError("a set of other widths was installed")
    except AssertionError as error:
        assert "feeds" in str(error)


def test_cosa_shared_off_is_the_official_float_codec_bit_for_bit():
    import torch

    official = _float_model_with_random_state("official")
    off = _float_model_with_random_state("gsclab.models.cosa_shared")
    with torch.no_grad():
        off.load_state_dict(official.state_dict())
    official.eval(), off.eval()
    with torch.no_grad():
        assert official.compress() == off.compress()


def test_cosa_shared_sends_no_render_mlp_and_the_decoder_rebuilds_it(tmp_path):
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models import shared_render
    from gsclab.models.cosa_shared import CompressedGaussianModel

    official = _float_model_with_random_state("official")
    spec = shared_render.spec_of(official)
    shared_render.save(tmp_path / "set32.pt", shared_render.build(spec, 32, seed=1), spec)
    model = _float_model_with_random_state("gsclab.models.cosa_shared", shared_mlp=str(tmp_path / "set32.pt"))
    with torch.no_grad():            # the same scene and entropy model as the official one; only the MLPs differ
        state = {k: v for k, v in official.state_dict().items() if not k.startswith(("mlp_opacity", "mlp_cov",
                                                                                     "mlp_color"))}
        model.load_state_dict(state, strict=False)
    official.eval(), model.eval()
    assert shared_render.frozen(model)
    with torch.no_grad():
        reference, bitstream = official.compress(), model.compress()
    official_parts, parts = ledger(reference, official), ledger(bitstream, model)
    assert parts["render_mlp"] == 0 and sum(components(parts).values()) == len(bitstream)
    assert len(reference) - len(bitstream) == official_parts["render_mlp"]
    assert parts["entropy_model"] == official_parts["entropy_model"]
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    assert decoded.current_fingerprint() == model.shared_fingerprint == model.current_fingerprint()
    s_off = model.log_offset_coding_scale.exp() + 1e-8
    active = model.hard_offset_mask[:, :, None].expand_as(model.offset)
    assert ((decoded.offset - model.offset).abs()[active] <= 0.5 / s_off + 1e-4).all()
    s_feat = model.log_feat_coding_scale.exp() + 1e-8
    assert ((decoded.anchor_feat - model.anchor_feat).abs() <= 0.5 / s_feat + 1e-4).all()
    # a wider random set (the control) round-trips the same way
    wide = _float_model_with_random_state("gsclab.models.cosa_shared", shared_random_hidden=48, shared_random_seed=2)
    wide.eval()
    with torch.no_grad():
        stream = wide.compress()
    again = CompressedGaussianModel(wide.cfg).cuda()
    again.decompress(stream)
    assert again.mlp_color[0].out_features == 48 and again.current_fingerprint() == wide.shared_fingerprint
    assert ledger(stream, again)["render_mlp"] == 0


def test_scaffold_shared_model_installs_the_set_frozen_and_saves_it(tmp_path):
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import scaffold_shared, shared_render

    official = scaffold_shared.scaffold_model.GaussianModel(32, 10, 0.001, 0.002, [16, 4, 1], [8, 2, 1], [1, 2, 4],
                                                            False, 0, 1, True, True, False)
    spec = shared_render.spec_of(official)
    shared_render.save(tmp_path / "set.pt", shared_render.build(spec, 40, seed=5), spec)
    scaffold_shared._CONFIG[:] = [scaffold_shared.ExperimentConfig()]
    scaffold_shared._CONFIG[0].shared.mlp = str(tmp_path / "set.pt")
    try:
        model = scaffold_shared.SharedGaussianModel(32, 10, 0.001, 0.002, [16, 4, 1], [8, 2, 1], [1, 2, 4],
                                                    False, 0, 1, True, True, False)
    finally:
        scaffold_shared._CONFIG.clear()
    assert shared_render.frozen(model) and model.mlp_opacity[0].out_features == 40
    assert model.shared_description["kind"] == "shared"
    (tmp_path / "ckpt").mkdir()
    model.save_mlp_checkpoints(tmp_path / "ckpt")
    traced = torch.jit.load(str(tmp_path / "ckpt" / "cov_mlp.pt"))
    reference = shared_render.load(tmp_path / "set.pt")[0]["cov"]
    for a, b in zip(traced.state_dict().values(), reference.state_dict().values()):
        assert torch.equal(a.cpu(), b.cpu())
    plain = scaffold_shared.SharedGaussianModel(32, 10, 0.001, 0.002, [16, 4, 1], [8, 2, 1], [1, 2, 4],
                                                False, 0, 1, True, True, False)
    assert plain.shared_description is None and not shared_render.frozen(plain)   # no config: the official stage


def test_scaffold_film_starts_at_the_shared_set_trains_only_the_film_and_carries_it_to_the_codec(tmp_path):
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import cosa_shared_film, film_render, scaffold_film, scaffold_shared, shared_render

    args = (32, 10, 0.001, 0.002, [16, 4, 1], [8, 2, 1], [1, 2, 4], False, 0, 1, True, True, False)
    spec = shared_render.spec_of(scaffold_shared.scaffold_model.GaussianModel(*args))
    shared_render.save(tmp_path / "set.pt", shared_render.build(spec, 40, seed=5), spec)
    cfg = scaffold_film.ExperimentConfig()
    cfg.shared.mlp, cfg.shared.film = str(tmp_path / "set.pt"), True
    scaffold_shared._CONFIG[:] = [cfg]
    try:
        model = scaffold_film.FilmGaussianModel(*args)
    finally:
        scaffold_shared._CONFIG.clear()
    assert isinstance(model.mlp_cov, film_render.FiLMed) and film_render.shared_frozen(model)
    assert model.shared_description["film"] and film_render.film_count(model) == 3 * 2 * 40
    assert shared_render.fingerprint(film_render.shared_part(model)) == model.shared_description["fingerprint"]
    x = torch.randn(64, model.mlp_color.shared[0].in_features, device="cuda")
    assert torch.equal(model.mlp_color(x), model.mlp_color.shared(x))        # identity at the start
    model.mlp_color(x).square().sum().backward()
    assert model.mlp_color.gamma.grad.abs().sum() > 0 and model.mlp_color.beta.grad.abs().sum() > 0
    assert model.mlp_color.shared[0].weight.grad is None                   # the set does not train
    with torch.no_grad():
        for attr in shared_render.ATTRS.values():
            getattr(model, attr).gamma.add_(0.2 * torch.randn_like(getattr(model, attr).gamma))
            getattr(model, attr).beta.add_(0.2 * torch.randn_like(getattr(model, attr).beta))
    assert not torch.equal(model.mlp_color(x), model.mlp_color.shared(x))
    (tmp_path / "ckpt").mkdir()
    model.save_mlp_checkpoints(tmp_path / "ckpt")                          # the official traced checkpoint
    traced = torch.jit.load(str(tmp_path / "ckpt" / "color_mlp.pt"))
    assert {"gamma", "beta", "shared.0.weight"} <= set(traced.state_dict())
    codec = cosa_shared_film.CompressedGaussianModel(cosa_shared_film.ModelConfig(   # the Scaffold model's flags
        shared_mlp=str(tmp_path / "set.pt"), shared_film=True, add_opacity_dist=True, add_cov_dist=True,
        add_color_dist=False)).cuda()
    with torch.no_grad():
        for name in ("opacity", "cov", "color"):                           # as the codec's Scaffold-GS loader does
            source = torch.jit.load(str(tmp_path / "ckpt" / f"{name}_mlp.pt"), map_location="cuda")
            getattr(codec, shared_render.ATTRS[name]).load_state_dict(source.state_dict())
        model.eval()
        for attr in shared_render.ATTRS.values():
            inputs = torch.randn(16, getattr(codec, attr).shared[0].in_features, device="cuda")
            assert torch.allclose(getattr(codec, attr)(inputs), getattr(model, attr)(inputs), atol=1e-6)
    assert codec.current_fingerprint() == codec.shared_fingerprint and film_render.shared_frozen(codec)


def test_cosa_shared_film_sends_only_the_film_and_the_decoder_reads_it(tmp_path):
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models import film_render, shared_render
    from gsclab.models.cosa_shared_film import CompressedGaussianModel

    official = _float_model_with_random_state("official")
    off = _float_model_with_random_state("gsclab.models.cosa_shared_film")
    with torch.no_grad():
        off.load_state_dict(official.state_dict())
    official.eval(), off.eval()
    with torch.no_grad():
        assert official.compress() == off.compress()                        # every switch off: the official codec
    spec = shared_render.spec_of(official)
    shared_render.save(tmp_path / "set32.pt", shared_render.build(spec, 32, seed=1), spec)
    plain = _float_model_with_random_state("gsclab.models.cosa_shared", shared_mlp=str(tmp_path / "set32.pt"))
    model = _float_model_with_random_state("gsclab.models.cosa_shared_film", shared_mlp=str(tmp_path / "set32.pt"),
                                           shared_film=True)
    with torch.no_grad():
        for attr in shared_render.ATTRS.values():
            getattr(model, attr).gamma.add_(0.3 * torch.randn_like(getattr(model, attr).gamma))
            getattr(model, attr).beta.add_(0.3 * torch.randn_like(getattr(model, attr).beta))
    plain.eval(), model.eval()
    names = {n for n, _ in model.coded_model_parameters()}
    assert {"mlp_opacity.gamma", "mlp_cov.beta"} <= names and not any(".shared." in n for n in names)
    with torch.no_grad():
        stream, reference = model.compress(), plain.compress()
    parts = ledger(stream, model)
    assert parts["render_mlp"] == 2 * film_render.film_count(model) == 2 * 6 * 32
    assert sum(components(parts).values()) == len(stream)
    assert parts["entropy_model"] == ledger(reference, plain)["entropy_model"]
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(stream)
    assert decoded.current_fingerprint() == model.shared_fingerprint
    for attr in shared_render.ATTRS.values():
        for p in ("gamma", "beta"):
            sent = getattr(getattr(model, attr), p).half().float()
            assert torch.equal(getattr(getattr(decoded, attr), p), sent), (attr, p)
    s_feat = model.log_feat_coding_scale.exp() + 1e-8
    assert ((decoded.anchor_feat - model.anchor_feat).abs() <= 0.5 / s_feat + 1e-4).all()


def test_scaffold_film_own_keeps_the_scenes_opacity_mlp_and_carries_it_to_the_codec(tmp_path):
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import (cosa_shared_film_own, film_render, partial_shared, scaffold_film_own, scaffold_shared,
                               shared_render)

    with pytest.raises(AssertionError):
        partial_shared.parse_own("opacity,cov,color")                      # one MLP at least stays shared
    with pytest.raises(AssertionError):
        partial_shared.parse_own("alpha")
    assert partial_shared.parse_own("color, opacity") == ("opacity", "color")
    args = (32, 10, 0.001, 0.002, [16, 4, 1], [8, 2, 1], [1, 2, 4], False, 0, 1, True, True, False)
    official = scaffold_shared.scaffold_model.GaussianModel(*args)
    spec = shared_render.spec_of(official)
    shared_render.save(tmp_path / "set.pt", shared_render.build(spec, 40, seed=5), spec)
    cfg = scaffold_film_own.ExperimentConfig()
    cfg.shared.mlp, cfg.shared.film, cfg.shared.own = str(tmp_path / "set.pt"), True, "opacity"
    scaffold_shared._CONFIG[:] = [cfg]
    try:
        model = scaffold_film_own.OwnGaussianModel(*args)
    finally:
        scaffold_shared._CONFIG.clear()
    # the opacity MLP is the official one (its structure, trained); covariance and colour are the set with a FiLM
    assert not isinstance(model.mlp_opacity, film_render.FiLMed) and model.mlp_opacity[0].out_features == 32
    assert all(p.requires_grad for p in model.mlp_opacity.parameters())
    assert isinstance(model.mlp_cov, film_render.FiLMed) and isinstance(model.mlp_color, film_render.FiLMed)
    assert model.mlp_cov.shared[0].out_features == 40 and partial_shared.frozen(model, ("cov", "color"))
    d = model.shared_description
    assert d["own"] == ["opacity"] and d["film"] and d["film_parameters"] == 2 * 2 * 40
    assert d["own_parameters"] == sum(p.numel() for p in official.mlp_opacity.parameters())
    stored = shared_render.load(tmp_path / "set.pt")[0]
    assert d["parts_fingerprint"] == partial_shared.fingerprint({n: stored[n] for n in ("cov", "color")})
    assert d["parts_fingerprint"] != partial_shared.fingerprint(stored)     # the opacity MLP is not part of it
    x = torch.randn(64, model.mlp_color.shared[0].in_features, device="cuda")
    assert torch.equal(model.mlp_color(x), model.mlp_color.shared(x))        # identity at the start
    xo = torch.randn(64, model.mlp_opacity[0].in_features, device="cuda")
    xc = torch.randn(64, model.mlp_cov.shared[0].in_features, device="cuda")
    (model.mlp_opacity(xo).square().sum() + model.mlp_cov(xc).square().sum() + model.mlp_color(x).square().sum()).backward()
    assert model.mlp_opacity[0].weight.grad.abs().sum() > 0                  # the scene's own MLP trains
    assert model.mlp_cov.gamma.grad.abs().sum() > 0 and model.mlp_color.beta.grad.abs().sum() > 0
    assert model.mlp_cov.shared[0].weight.grad is None and model.mlp_color.shared[2].weight.grad is None
    with torch.no_grad():
        for attr in ("mlp_cov", "mlp_color"):
            getattr(model, attr).gamma.add_(0.2 * torch.randn_like(getattr(model, attr).gamma))
            getattr(model, attr).beta.add_(0.2 * torch.randn_like(getattr(model, attr).beta))
        model.mlp_opacity[2].weight.add_(0.1)
    (tmp_path / "ckpt").mkdir()
    model.save_mlp_checkpoints(tmp_path / "ckpt")                          # the official traced checkpoint
    assert set(torch.jit.load(str(tmp_path / "ckpt" / "opacity_mlp.pt")).state_dict()) == {
        "0.weight", "0.bias", "2.weight", "2.bias"}
    assert {"gamma", "beta", "shared.0.weight"} <= set(torch.jit.load(str(tmp_path / "ckpt" / "cov_mlp.pt")).state_dict())
    codec = cosa_shared_film_own.CompressedGaussianModel(cosa_shared_film_own.ModelConfig(   # the Scaffold model's flags
        shared_mlp=str(tmp_path / "set.pt"), shared_film=True, shared_own="opacity", add_opacity_dist=True,
        add_cov_dist=True, add_color_dist=False)).cuda()
    assert not isinstance(codec.mlp_opacity, film_render.FiLMed) and codec.mlp_opacity[0].out_features == 32
    with torch.no_grad():
        for name in ("opacity", "cov", "color"):                           # as the codec's Scaffold-GS loader does
            source = torch.jit.load(str(tmp_path / "ckpt" / f"{name}_mlp.pt"), map_location="cuda")
            getattr(codec, shared_render.ATTRS[name]).load_state_dict(source.state_dict())
        model.eval()
        for attr in shared_render.ATTRS.values():
            module = getattr(codec, attr)
            width = (module.shared if isinstance(module, film_render.FiLMed) else module)[0].in_features
            inputs = torch.randn(16, width, device="cuda")
            assert torch.allclose(module(inputs), getattr(model, attr)(inputs), atol=1e-6)
    assert codec.current_parts_fingerprint() == codec.parts_fingerprint == d["parts_fingerprint"]
    assert partial_shared.frozen(codec, ("cov", "color"))


def test_cosa_shared_film_own_sends_the_own_mlp_and_the_films_and_the_decoder_reads_them(tmp_path):
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models import partial_shared, shared_render
    from gsclab.models.cosa_shared_film_own import CompressedGaussianModel

    official = _float_model_with_random_state("official")
    spec = shared_render.spec_of(official)
    shared_render.save(tmp_path / "set32.pt", shared_render.build(spec, 32, seed=1), spec)
    full = _float_model_with_random_state("gsclab.models.cosa_shared_film", shared_mlp=str(tmp_path / "set32.pt"),
                                          shared_film=True)
    model = _float_model_with_random_state("gsclab.models.cosa_shared_film_own", shared_mlp=str(tmp_path / "set32.pt"),
                                           shared_film=True, shared_own="opacity")
    with torch.no_grad():
        for attr in ("mlp_cov", "mlp_color"):
            getattr(model, attr).gamma.add_(0.3 * torch.randn_like(getattr(model, attr).gamma))
            getattr(model, attr).beta.add_(0.3 * torch.randn_like(getattr(model, attr).beta))
    full.eval(), model.eval()
    names = {n for n, _ in model.coded_model_parameters()}
    assert {"mlp_opacity.0.weight", "mlp_opacity.2.bias", "mlp_cov.gamma", "mlp_color.beta"} <= names
    assert not any(".shared." in n for n in names) and "mlp_opacity.gamma" not in names
    with torch.no_grad():
        stream, reference = model.compress(), full.compress()
    parts = ledger(stream, model)
    own = partial_shared.own_count(model, ("opacity",))
    assert own == sum(p.numel() for p in official.mlp_opacity.parameters())
    assert parts["render_mlp"] == 2 * (own + partial_shared.film_count(model, ("cov", "color"))) == 2 * (own + 4 * 32)
    assert sum(components(parts).values()) == len(stream)
    assert parts["entropy_model"] == ledger(reference, full)["entropy_model"]
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(stream)
    assert decoded.parts_fingerprint == model.parts_fingerprint == decoded.current_parts_fingerprint()
    for (name, sent), (name2, got) in zip(model.mlp_opacity.named_parameters(), decoded.mlp_opacity.named_parameters()):
        assert name == name2 and torch.equal(got, sent.half().float()), name
    for attr in ("mlp_cov", "mlp_color"):
        for p in ("gamma", "beta"):
            assert torch.equal(getattr(getattr(decoded, attr), p), getattr(getattr(model, attr), p).half().float())
    s_feat = model.log_feat_coding_scale.exp() + 1e-8
    assert ((decoded.anchor_feat - model.anchor_feat).abs() <= 0.5 / s_feat + 1e-4).all()


def test_shape_tables_save_on_non_gaussian_symbols_and_not_on_gaussian_ones():
    import numpy as np
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.probes import shape_tables as st

    rng = np.random.default_rng(0)
    level = 40                                                    # sigma about 1.2
    sigma = st.sigma_of(level)
    n = 200_000
    gauss = np.round(rng.normal(0, sigma, n)).astype(np.int64)
    laplace = np.round(rng.laplace(0, sigma / np.sqrt(2), n)).astype(np.int64)   # the same variance, another shape
    levels = np.full(n, level)
    b0 = np.full(n, 99.0)                                        # never used: every symbol is tabled
    for r, shaped in ((gauss, False), (laplace, True)):
        c = st.counts([(r, levels, b0)])
        reference = st.gaussian_bits(r, levels, b0)
        table = st.table_bits(r, levels, b0, c)
        refit = st.refit_sigma_bits(r, levels, b0, c)
        if shaped:
            assert table < 0.97 * reference and table < refit      # the shape, not just sigma, is what saves
        else:
            assert abs(table / reference - 1) < 0.002 and abs(refit / reference - 1) < 0.002
    high = np.full(n, st.table_levels() + 3)                     # a level above the tabled ones keeps b0
    assert st.table_bits(gauss, high, b0, st.counts([(gauss, high, b0)])) == float(b0.sum())


def test_orbit_slices_off_is_orbit_t_bit_for_bit():
    import torch

    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_gl", **orbit)
    off = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_slices", **orbit)
    with torch.no_grad():
        off.load_state_dict(base.state_dict())
        base.orbit_generator.normal_(0, 0.2), base.orbit_log_channel_scale.normal_(0, 0.3)
        off.orbit_generator.copy_(base.orbit_generator), off.orbit_log_channel_scale.copy_(base.orbit_log_channel_scale)
    base.eval(), off.eval()
    with torch.no_grad():
        assert base.compress() == off.compress()


def _orbit_slices_model(**cfg):
    import torch

    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    model = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_slices", feat_slices=4, **orbit, **cfg)
    with torch.no_grad():
        for p in model.feat_slice_entropy.parameters():
            p.add_(torch.randn_like(p) * 0.2)                    # heads that read the slices before them
        model.orbit_generator.normal_(0, 0.2)
        model.orbit_log_channel_scale.normal_(0, 0.3)
    return model


def test_orbit_slices_round_trip_slice_by_slice_with_and_without_the_dictionary():
    import torch
    from gsclab.bitstream import components, ledger

    from gsclab.models.cosa_orbit_slices import CompressedGaussianModel

    for entries in (0, 16):
        model = _orbit_slices_model(slice_dict_entries=entries)
        model.eval()
        heads = model.feat_slice_entropy
        with torch.no_grad():
            context = model.construct_anchor_context()[0]
            y = model.anchor_feat @ model.orbit_q().T
            m1, _ = heads.predict(1, context, [y[:, heads.columns(0)]])
            m1b, _ = heads.predict(1, context, [y[:, heads.columns(0)] + 1.0])
            assert (m1 - m1b).abs().max() > 1e-3                 # slice 1 reads slice 0
            s0 = model.log_feat_coding_scale.exp() + 1e-8
            folded = y * (model.feat_coding_scales() / s0)
            before = [t.detach().clone() for t in model.folded_tensors()]
            bitstream = model.compress()
            assert all(torch.equal(a, b) for a, b in zip(before, model.folded_tensors()))   # the fold is undone
        decoded = CompressedGaussianModel(model.cfg).cuda()
        decoded.decompress(bitstream)
        assert ((decoded.anchor_feat - folded).abs() <= 0.5 / s0 + 1e-4).all()
        parts = ledger(bitstream, decoded)
        assert sum(components(parts).values()) == len(bitstream)
        n_slices = sum(p.numel() for p in model.feat_slice_entropy.parameters())
        base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_gl", orbit_rotation=True,
                                                 orbit_channel_steps=True)
        base.eval()
        with torch.no_grad():
            base_parts = ledger(base.compress(), base)
        n_head = sum(p.numel() for p in base.feat_context_entropy.parameters())
        assert parts["entropy_model"] - base_parts["entropy_model"] == 2 * (n_slices - n_head)   # fp16, head replaced
        if entries:
            assert torch.allclose(heads.last_attention.sum(1), torch.ones(len(heads.last_attention), device="cuda"))


def test_orbit_slices_training_rate_reaches_the_heads_and_the_features():
    import torch
    from scaffold_codec.config import TrainConfig

    model = _orbit_slices_model(slice_dict_entries=8)
    model.train_cfg = TrainConfig()
    model.train()
    rate, noise = model(1)
    assert torch.isfinite(rate.feat_bits) and float(rate.feat_bits.detach()) > 0
    rate.feat_bits.backward()
    heads = model.feat_slice_entropy
    assert all(h[0].weight.grad is not None and h[0].weight.grad.abs().sum() > 0 for h in heads.heads)
    assert heads.table.grad is not None and model.anchor_feat.grad.abs().sum() > 0
    assert model.orbit_generator.grad is not None


def test_orbit_slices_recomputed_heads_give_the_same_values_and_gradients():
    import torch

    heads = _orbit_slices_model(slice_dict_entries=8).feat_slice_entropy
    with torch.no_grad():
        for p in heads.parameters():
            p.add_(0.1 * torch.randn_like(p))                        # past the zero initialisation of last layers
    context = torch.randn(50, heads.context, device="cuda", requires_grad=True)
    decoded = [torch.randn(50, heads.width, device="cuda", requires_grad=True) for _ in range(heads.slices - 1)]
    results = []
    for recompute in (True, False):
        for p in (*heads.parameters(), context, *decoded):
            p.grad = None
        out = heads.predict(3, context, decoded) if recompute else heads._predict(3, context, *decoded)
        (out[0].square().sum() + out[1].sin().sum()).backward()
        results.append(([o.detach().clone() for o in out],
                        [p.grad.clone() for p in (heads.table, heads.queries[3].weight, context, *decoded)]))
    (values_r, grads_r), (values_p, grads_p) = results
    assert all(torch.equal(a, b) for a, b in zip(values_r, values_p))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads_r, grads_p))


def _official_checkpoint(tmp_path, iteration=30000):
    """A random official float model saved as a trained run's final.pt (30K schedule, mask finalised at 25K)."""
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.config import TrainConfig

    source = _float_model_with_random_state("official")
    train_cfg = TrainConfig()
    train_cfg.iterations, train_cfg.offset_mask_prune_iterations = iteration, [25000]
    source.training_setup(train_cfg)
    path = tmp_path / "final.pt"
    source.save_checkpoint(path, iteration)
    return source, train_cfg, path


def test_warmstart_continues_a_source_as_orbit_t_with_final_rates_and_the_same_coder(tmp_path):
    import copy
    import torch
    from gsclab.models.warmstart import load_warm

    source, train_cfg, path = _official_checkpoint(tmp_path)
    run_cfg = copy.copy(train_cfg)
    run_cfg.iterations = 35000                                          # the warm run continues for K = 5,000
    orbit = _float_model_with_random_state("gsclab.models.cosa_orbit", n=120, seed=7,
                                           orbit_rotation=True, orbit_channel_steps=True)
    assert load_warm(orbit, path, run_cfg) == 30000
    for name in ("anchor", "anchor_feat", "offset", "anchor_latents", "log_gaussian_scaling", "log_feat_coding_scale"):
        assert torch.equal(getattr(orbit, name), getattr(source, name)), name
    assert torch.equal(orbit.hard_offset_mask, source.hard_offset_mask)
    assert not orbit.offset_mask_logits.requires_grad                      # the source's mask stays final
    assert not orbit.orbit_generator.any() and not orbit.orbit_log_channel_scale.any()     # Q = I, unit steps
    assert len(orbit.optimizer.state) == 0                                 # Adam starts empty
    names = {g["name"] for g in orbit.optimizer.param_groups if any(p is orbit.orbit_generator for p in g["params"])}
    assert names == {"codec"}
    orbit.update_learning_rate(30001, 30001)
    lr = {g["name"]: g["lr"] for g in orbit.optimizer.param_groups}
    for group, final in (("offset", train_cfg.offset_lr_final), ("codec", train_cfg.codec_lr_final),
                         ("anchor_latent", train_cfg.anchor_latent_lr_final), ("feat", train_cfg.feat_lr_final),
                         ("mlp_color", train_cfg.mlp_color_lr_final)):
        assert abs(lr[group] - final) <= 1e-9 * max(final, 1e-12) + 1e-15, group
    orbit.update_learning_rate(35000, 35000)
    assert {g["name"]: g["lr"] for g in orbit.optimizer.param_groups} == lr     # flat to the end of the run
    source.eval(), orbit.eval()
    with torch.no_grad():
        assert orbit.compress() == source.compress()                        # K = 0 reproduces the source bit for bit


def test_warmstart_keeps_the_initial_values_of_parameters_the_source_lacks(tmp_path):
    import torch
    from gsclab.models.warmstart import load_warm

    source, train_cfg, path = _official_checkpoint(tmp_path)
    model = _float_model_with_random_state("gsclab.models.cosa_orbit_dict", n=120, seed=3, dict_entries=16,
                                           orbit_rotation=True, orbit_channel_steps=True)
    initial = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("dict_")}
    assert initial and load_warm(model, path, train_cfg) == 30000
    for name, value in initial.items():
        assert torch.equal(dict(model.named_parameters())[name], value), name
    assert torch.equal(model.anchor_feat, source.anchor_feat)
    head, source_head = model.feat_context_entropy[-1], source.feat_context_entropy[-1]
    assert torch.equal(head.weight, source_head.weight)


def test_warmstart_can_keep_the_source_s_adam_and_anneal_every_rate_by_its_factor(tmp_path, monkeypatch):
    import torch
    import gsclab.models.warmstart as warmstart

    source, train_cfg, _ = _official_checkpoint(tmp_path)
    generator = torch.Generator().manual_seed(0)
    for group in source.optimizer.param_groups:
        for p in group["params"]:
            if p.requires_grad:
                p.grad = torch.randn(p.shape, generator=generator).to(p)
    source.update_learning_rate(30000, 30000)
    source.optimizer.step()                                                 # Adam's moments are no longer zero
    path = tmp_path / "stepped.pt"
    source.save_checkpoint(path, 30000)
    for key, value in (("optimizer", "keep"), ("anneal", 0.01), ("iterations", 2500)):
        monkeypatch.setitem(warmstart.OPTIONS, key, value)
    model = _float_model_with_random_state("official", n=120, seed=5)
    assert warmstart.load_warm(model, path, train_cfg) == 30000
    kept, saved = model.optimizer.state_dict()["state"], source.optimizer.state_dict()["state"]
    assert saved and kept.keys() == saved.keys()
    for k in saved:
        for moment in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(kept[k][moment], saved[k][moment]), (k, moment)
    rates = {}
    for iteration in (30000, 31250, 32500, 33000):
        model.update_learning_rate(iteration, iteration)
        rates[iteration] = {g["name"]: g["lr"] for g in model.optimizer.param_groups}
    assert any(final > 0 for final in rates[30000].values())
    for name, final in rates[30000].items():                               # every group, K/2 and K on
        assert math.isclose(rates[31250][name], final * 0.1, rel_tol=1e-9, abs_tol=1e-18), name
        assert math.isclose(rates[32500][name], final * 0.01, rel_tol=1e-9, abs_tol=1e-18), name
        assert rates[33000][name] == rates[32500][name], name              # held after K
    assert warmstart.anneal_factor(31250, 30000, 2500, 1.0) == 1.0           # E040's default: the final rates
    assert warmstart.anneal_factor(30000, 30000, 0, 0.01) == 1.0             # K = 0
    orbit = _float_model_with_random_state("gsclab.models.cosa_orbit", n=120, seed=7,
                                           orbit_rotation=True, orbit_channel_steps=True)
    with pytest.raises(ValueError):                                         # a variant's new parameters: no Adam
        warmstart.load_warm(orbit, path, train_cfg)


def test_warm_runs_resolve_the_variant_they_trained(tmp_path):
    import json
    from gsclab.bitstream import ensure_cosa_importable, model_and_config_loader
    from gsclab.models.warmstart import split_warm

    ensure_cosa_importable()
    import gsclab.models.cosa_orbit as orbit
    from scaffold_codec import CompressedGaussianModel as Official

    assert split_warm(["c.yaml", "warm.module=m", "a=1", "warm.iterations=5"]) == (
        {"module": "m", "iterations": "5"}, ["c.yaml", "a=1"])
    run = tmp_path / "run"
    run.mkdir()
    launch = {"module": "gsclab.models.warmstart",
              "overrides": ["warm.module=gsclab.models.cosa_orbit", "warm.source=x", "warm.iterations=5"]}
    (run / "launch.json").write_text(json.dumps(launch))
    assert model_and_config_loader(run, int_codec=False) == (orbit.CompressedGaussianModel, orbit.load_config)
    launch["overrides"][0] = "warm.module=scaffold_codec.train"
    (run / "launch.json").write_text(json.dumps(launch))
    assert model_and_config_loader(run, int_codec=False)[0] is Official


def _shared_prior_model(module="gsclab.models.cosa_shared_prior", seed=0, **cfg):
    """An Orbit-L model with the dictionary and a random scene, its gauge and dictionary moved off their start."""
    import torch

    cfg = {"orbit_linear": True, "dict_entries": 16, "dict_dim": 8, "dict_hidden": 16, **cfg}
    model = _orbit_gl_model_with_random_state(module=module, seed=seed, **cfg)
    with torch.no_grad():
        torch.manual_seed(seed + 7)
        ffn = [p.normal_(0, 0.3) for p in model.dict_ffn.parameters()]     # (a shared prior from a file keeps its own)
        if getattr(model, "_start_payload", None) is not None:              # gsclab.models.cosa_dict_prior (E048)
            model.install_start()
        elif getattr(model, "prior_shared", False):
            shared_prior_module = __import__("gsclab.models.shared_prior", fromlist=["install"])
            shared_prior_module.install(model, model._shared_payload)
        model.orbit_linear_generator.normal_(0, 0.1)
    return model


def test_shared_prior_off_is_orbit_dict_and_on_sends_only_the_scene_parts(tmp_path):
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models import shared_prior
    from gsclab.models.cosa_shared_prior import CompressedGaussianModel

    base = _shared_prior_model(module="gsclab.models.cosa_orbit_dict")
    off = _shared_prior_model()
    with torch.no_grad():
        off.load_state_dict(base.state_dict())
    base.eval(), off.eval()
    with torch.no_grad():
        reference = base.compress()
        assert off.compress() == reference                                  # no prior file: E033's model, bit for bit
    names = shared_prior.shared_names(base)
    assert any(n.startswith("dict_") for n in names) and "feat_context_entropy.0.weight" in names
    assert not any(n.startswith(("anchor_coord_encoder", "position_scaling_encoder", "position_scaling_entropy.2",
                                 "gaussian_scaling_entropy.2", "orbit_", "mlp_")) for n in names)
    digest = shared_prior.save(tmp_path / "prior.pt", base, meta={"test": True})
    model = _shared_prior_model(shared_prior=str(tmp_path / "prior.pt"))
    assert model.prior_shared and shared_prior.frozen(model) and shared_prior.current_fingerprint(model) == digest
    with torch.no_grad():                    # the same scene and scene parts as base; the prior came from the file
        model.load_state_dict({k: v for k, v in base.state_dict().items() if k not in names}, strict=False)
    model.eval()
    with torch.no_grad():
        bitstream = model.compress()
    base_parts, parts = ledger(reference, base), ledger(bitstream, model)
    assert sum(components(parts).values()) == len(bitstream)
    n_shared = sum(p.numel() for p in shared_prior.shared_parameters(model))
    assert len(reference) - len(bitstream) == 2 * n_shared                  # exactly the prior's fp16 bytes
    scene_parts = ("anchor_coord_encoder.", "position_scaling_encoder.", "position_scaling_entropy.2.",
                   "gaussian_scaling_entropy.2.")
    n_scene = sum(p.numel() for n, p in model.named_parameters() if n.startswith(scene_parts))
    assert parts["entropy_model"] == 2 * n_scene and base_parts["entropy_model"] - parts["entropy_model"] == 2 * n_shared
    assert parts["render_mlp"] == base_parts["render_mlp"]
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    assert decoded.shared_prior_fingerprint == digest == shared_prior.current_fingerprint(decoded)
    s_feat = model.log_feat_coding_scale.exp() + 1e-8
    z = model.anchor_feat @ model.orbit_m().T                               # Orbit-L codes z = M f; the head is shared
    assert ((decoded.anchor_feat - z).abs() <= 0.5 / s_feat + 1e-4).all()
    s_off = model.log_offset_coding_scale.exp() + 1e-8
    active = model.hard_offset_mask[:, :, None].expand_as(model.offset)
    assert ((decoded.offset - model.offset).abs()[active] <= 0.5 / s_off + 1e-4).all()
    for name, value in shared_prior.shared_state(model).items():           # the fold left the shared head alone
        assert torch.equal(value, shared_prior.shared_state(decoded)[name]), name


def test_shared_prior_is_put_back_after_the_scaffold_load_and_refuses_orbit_t(tmp_path, monkeypatch):
    import pytest
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import cosa_orbit_klt, shared_prior
    from gsclab.models.cosa_shared_prior import ExperimentConfig, check

    base = _shared_prior_model(seed=3)
    with torch.no_grad():
        for p in shared_prior.shared_parameters(base):
            p.add_(torch.randn_like(p) * 0.1)
    digest = shared_prior.save(tmp_path / "prior.pt", base)
    model = _shared_prior_model(shared_prior=str(tmp_path / "prior.pt"))
    # COSA's Scaffold load re-initialises every entropy head (here: only that part of it)
    monkeypatch.setattr(cosa_orbit_klt.CompressedGaussianModel, "load_scaffold_model",
                        lambda self, path: self.initialize_entropy_heads())
    with torch.no_grad():
        model.position_scaling_entropy[-1].bias.fill_(123.0)
    model.load_scaffold_model("unused")
    assert shared_prior.current_fingerprint(model) == digest and shared_prior.frozen(model)
    assert (model.position_scaling_entropy[-1].bias != 123.0).all()           # the scene's own head: COSA's start
    cfg = ExperimentConfig()
    cfg.model.shared_prior, cfg.model.orbit_rotation = str(tmp_path / "prior.pt"), True
    with pytest.raises(AssertionError):
        check(cfg)
    with pytest.raises(AssertionError):                                      # another dictionary: other parameters
        _shared_prior_model(dict_entries=8, shared_prior=str(tmp_path / "prior.pt"))


def test_dict_prior_shares_only_the_dictionary_and_sends_the_prior_it_starts_from(tmp_path, monkeypatch):
    import pytest
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models import cosa_orbit_klt, shared_prior
    from gsclab.models.cosa_dict_prior import CompressedGaussianModel

    base = _shared_prior_model(module="gsclab.models.cosa_orbit_dict", seed=5)
    with torch.no_grad():
        for p in shared_prior.shared_parameters(base):                         # a pretraining's prior and dictionary
            p.add_(torch.randn_like(p) * 0.1)
    shared_prior.save(tmp_path / "pd.pt", base)
    start = shared_prior.load(tmp_path / "pd.pt")["state"]
    model = _shared_prior_model(module="gsclab.models.cosa_dict_prior", seed=5, shared_prior=str(tmp_path / "pd.pt"))
    frozen = shared_prior.shared_names(model)
    assert frozen and all(n.startswith("dict_") for n in frozen) and model.prior_shared
    params = dict(model.named_parameters())
    for name, value in start.items():                         # every part of the file is the start; only the dictionary is frozen
        assert torch.equal(params[name].detach().cpu(), value), name
        assert params[name].requires_grad == (name not in frozen), name
    # COSA's Scaffold load re-initialises the entropy heads: the start comes back, the scene's own heads keep COSA's
    monkeypatch.setattr(cosa_orbit_klt.CompressedGaussianModel, "load_scaffold_model",
                        lambda self, path: self.initialize_entropy_heads())
    with torch.no_grad():
        model.position_scaling_entropy[-1].bias.fill_(123.0)
    model.load_scaffold_model("unused")
    for name, value in start.items():
        assert torch.equal(params[name].detach().cpu(), value), name
    assert (model.position_scaling_entropy[-1].bias != 123.0).all()
    with torch.no_grad():                                     # the scene's training moves the prior, not the dictionary
        for name in start:
            if name not in frozen:
                params[name].add_(torch.randn_like(params[name]) * 0.05)
    model.eval(), base.eval()
    with torch.no_grad():
        bitstream, reference = model.compress(), base.compress()
    parts, base_parts = ledger(bitstream, model), ledger(reference, base)
    assert sum(components(parts).values()) == len(bitstream)
    n_dict = sum(params[n].numel() for n in frozen)
    assert parts["entropy_model"] == base_parts["entropy_model"] - 2 * n_dict   # all of COSA's model is sent, not the dictionary
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    sent = dict(decoded.named_parameters())
    for name in start:
        if name in frozen:
            assert torch.equal(sent[name], params[name]), name                   # from the file, bit for bit
        else:
            assert torch.equal(sent[name], params[name].half().float()), name    # from the bitstream (fp16)
    assert decoded.shared_prior_fingerprint == model.shared_prior_fingerprint == shared_prior.current_fingerprint(decoded)
    with torch.no_grad():
        model.dict_table.add_(1.0)
    with pytest.raises(AssertionError):                                          # a moved dictionary is refused
        model.compress()
    # without a dictionary (E048's A): nothing is shared, the file is the start only, everything is sent
    plain = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit_dict", seed=6, orbit_linear=True)
    shared_prior.save(tmp_path / "p.pt", plain)
    alone = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_dict_prior", seed=6, orbit_linear=True,
                                              shared_prior=str(tmp_path / "p.pt"))
    alone_params = dict(alone.named_parameters())
    assert shared_prior.shared_names(alone) == []
    assert all(alone_params[n].requires_grad for n in shared_prior.load(tmp_path / "p.pt")["names"])
    alone.eval(), plain.eval()
    with torch.no_grad():
        assert ledger(alone.compress(), alone)["entropy_model"] == ledger(plain.compress(), plain)["entropy_model"]


def test_prior_pretraining_ties_one_prior_that_every_scene_trains_and_keeps_scene_parts_apart():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.config import TrainConfig
    from gsclab.models import shared_prior
    from gsclab.models.cosa_prior_pretrain import PretrainModel, shared_optimiser

    scenes = [_shared_prior_model(module="gsclab.models.cosa_prior_pretrain", seed=s) for s in (0, 1)]
    assert all(isinstance(m, PretrainModel) for m in scenes)
    before = {n: p.detach().clone() for n, p in shared_prior.shared_state(scenes[0]).items()}
    shared = shared_prior.tie(scenes)
    for name, parameter in shared_prior.shared_state(scenes[1]).items():
        assert parameter is shared_prior.shared_state(scenes[0])[name]
    assert scenes[0].anchor_coord_encoder[0].weight is not scenes[1].anchor_coord_encoder[0].weight
    assert scenes[0].position_scaling_entropy[-1].weight is not scenes[1].position_scaling_entropy[-1].weight
    ids = frozenset(id(p) for p in shared)
    train_cfg = TrainConfig()
    for m in scenes:
        m.shared_ids = ids
        m.training_setup(train_cfg)
        m.train()
        assert not any(id(p) in ids for g in m.optimizer.param_groups for p in g["params"])
        assert any(p is m.anchor_coord_encoder[0].weight for g in m.optimizer.param_groups for p in g["params"])
    optimiser = shared_optimiser(type("C", (), {"train": train_cfg})(), shared)
    for g in optimiser.param_groups:
        g["lr"] = 1e-3
    grads = []
    for m in scenes:                         # each scene's rate reaches the shared prior and only its own scene parts
        summary, _ = m(100)
        (summary.feat_bits + summary.offset_bits + summary.anchor_latent_bits).backward()
        grads.append(scenes[0].feat_context_entropy[0].weight.grad.clone())
        assert m.anchor_coord_encoder[0].weight.grad is not None
        other = scenes[1 - scenes.index(m)]
        assert other.anchor_coord_encoder[0].weight.grad is None
        m.optimizer.step(), m.optimizer.zero_grad(set_to_none=True)
        optimiser.step(), optimiser.zero_grad(set_to_none=True)
    assert not torch.allclose(grads[0], grads[1])
    after = shared_prior.shared_state(scenes[1])
    assert not torch.equal(after["feat_context_entropy.0.weight"], before["feat_context_entropy.0.weight"])
    assert shared_prior.current_fingerprint(scenes[0]) == shared_prior.current_fingerprint(scenes[1])


def test_anchor_geometry_describes_the_set_not_its_order_and_sees_planes_and_lines():
    import numpy as np

    from gsclab.models import anchor_geometry as ag

    xs, ys = np.meshgrid(np.arange(0, 90, 3), np.arange(0, 90, 3))
    plane = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, 5)))            # z = 5, spacing 3
    line = np.column_stack((np.arange(0, 90, 3), np.full(30, 60), np.full(30, 40)))    # along x, away from the plane
    coords = np.concatenate((plane, line))
    d = ag.describe(coords, scales=3).numpy()
    assert d.shape == (len(coords), 15) and np.isfinite(d).all()
    assert ag.typical_spacing(coords) == 3.0 and ag.cell_sizes(3.0, 3) == [3, 6, 12]
    order = np.random.default_rng(0).permutation(len(coords))
    assert np.array_equal(ag.describe(coords[order], scales=3).numpy(), d[order])      # the set, not its order
    floor = np.log(ag.EIGEN_FLOOR)
    on_plane, on_line = 15 * 30 + 15, len(plane) + 15                                  # (45, 45, 5) and (45, 60, 40)
    big = d[:, 10:15]                                                                  # cells of 12 around the anchor
    assert big[on_plane, 0] == np.float32(np.log(144))                                 # 12 x 12 plane anchors
    assert big[on_plane, 1] > floor + 1 and big[on_plane, 2] > floor + 1 and big[on_plane, 3] == np.float32(floor)
    assert big[on_line, 0] == np.float32(np.log(12)) and big[on_line, 1] > floor + 1
    assert big[on_line, 2] == np.float32(floor) and big[on_line, 3] == np.float32(floor)
    assert ag.signature(__import__("torch").from_numpy(coords)) != ag.signature(__import__("torch").from_numpy(coords[1:]))


def _geo_model(seed=0, module="gsclab.models.cosa_orbit_geo", **cfg):
    """An Orbit-T model (rotation and channel steps) of the geometric-context family with a random scene."""
    cfg = {"orbit_rotation": True, "orbit_channel_steps": True, **cfg}
    return _orbit_gl_model_with_random_state(module=module, seed=seed, **cfg)


def test_orbit_geo_off_is_orbit_t_and_on_starts_from_it_and_the_decoder_rebuilds_the_description():
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models.cosa_orbit_geo import CompressedGaussianModel

    base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit", orbit_rotation=True,
                                             orbit_channel_steps=True)
    off = _geo_model()
    with torch.no_grad():
        off.load_state_dict(base.state_dict())
    base.eval(), off.eval()
    with torch.no_grad():
        reference = base.compress()
        assert off.compress() == reference                                  # geo_width 0: Orbit-T, bit for bit
    on = _geo_model(geo_width=8, geo_scales=3)
    with torch.no_grad():
        on.load_state_dict(base.state_dict(), strict=False)
    on.eval()
    with torch.no_grad():
        start = on.compress()
    n_geo = sum(p.numel() for n, p in on.named_parameters() if n.startswith("geo_"))
    assert len(start) - len(reference) == 2 * n_geo                         # the projection starts at zero
    base_parts, parts = ledger(reference, base), ledger(start, on)
    for stream in ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent"):
        assert parts[stream] == base_parts[stream], stream
    assert parts["entropy_model"] - base_parts["entropy_model"] == 2 * n_geo
    with torch.no_grad():
        torch.manual_seed(11)
        for name, parameter in on.named_parameters():
            if name.startswith("geo_"):
                parameter.normal_(0, 0.3)
        bitstream = on.compress()
    assert bitstream != start and sum(components(ledger(bitstream, on)).values()) == len(bitstream)
    decoded = CompressedGaussianModel(on.cfg).cuda()
    decoded.decompress(bitstream)
    assert torch.equal(decoded.geo_description.cpu(), on.geo_description.cpu())   # rebuilt from the decoded anchors
    s_off = on.log_offset_coding_scale.exp() + 1e-8
    active = on.hard_offset_mask[:, :, None].expand_as(on.offset)
    assert ((decoded.offset - on.offset).abs()[active] <= 0.5 / s_off + 1e-4).all()
    s_scale = on.log_gaussian_scaling_coding_scale.exp() + 1e-8
    assert ((decoded.log_gaussian_scaling - on.log_gaussian_scaling).abs() <= 0.5 / s_scale + 1e-4).all()
    with torch.no_grad():                                                   # a smaller anchor set: a new description
        keep = torch.arange(on.anchor.shape[0], device="cuda") % 3 != 0
        on.anchor_coords = on.anchor_coords[keep].contiguous()
        on.set_anchor(on.anchor[keep])
    assert on.geo_refresh().shape == (int(keep.sum()), 15)


def test_orbit_geo_shared_block_is_frozen_left_out_of_the_container_and_rebuilt_by_the_decoder(tmp_path):
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models import shared_prior
    from gsclab.models.cosa_orbit_geo import CompressedGaussianModel

    geo = dict(geo_width=8, geo_scales=3, geo_dict_entries=8, geo_dict_dim=4, geo_dict_hidden=8)
    base = _geo_model(**geo)
    with torch.no_grad():
        torch.manual_seed(5)
        for name, parameter in base.named_parameters():
            if name.startswith("geo_"):
                parameter.normal_(0, 0.3)
    names = shared_prior.shared_names(base)
    assert names and all(n.startswith(("geo_encoder.", "geo_dict_")) for n in names)
    assert not any(n.startswith(("geo_project", "anchor_coord_encoder", "feat_context_entropy")) for n in names)
    digest = shared_prior.save(tmp_path / "geo.pt", base)
    model = _geo_model(shared_prior=str(tmp_path / "geo.pt"), **geo)
    assert model.prior_shared and shared_prior.frozen(model) and shared_prior.current_fingerprint(model) == digest
    with torch.no_grad():                    # the same scene and scene parts as base; the block came from the file
        model.load_state_dict({k: v for k, v in base.state_dict().items() if k not in names}, strict=False)
    base.eval(), model.eval()
    with torch.no_grad():
        reference, bitstream = base.compress(), model.compress()
    n_shared = sum(p.numel() for p in shared_prior.shared_parameters(model))
    assert len(reference) - len(bitstream) == 2 * n_shared                  # exactly the block's fp16 bytes
    assert sum(components(ledger(bitstream, model)).values()) == len(bitstream)
    assert model.geo_last_attention.shape == (model.anchor.shape[0], 8)
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    assert decoded.shared_prior_fingerprint == digest == shared_prior.current_fingerprint(decoded)
    s_off = model.log_offset_coding_scale.exp() + 1e-8
    active = model.hard_offset_mask[:, :, None].expand_as(model.offset)
    assert ((decoded.offset - model.offset).abs()[active] <= 0.5 / s_off + 1e-4).all()


def test_orbit_geo_norm_query_ignores_a_shared_component_and_the_decoder_follows():
    import math
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models.cosa_orbit_geo import CompressedGaussianModel

    geo = dict(geo_width=8, geo_scales=3, geo_dict_entries=8, geo_dict_dim=4, geo_dict_hidden=8)
    off = _geo_model(**geo)
    on = _geo_model(geo_dict_norm=True, **geo)
    with torch.no_grad():
        torch.manual_seed(5)
        for name, parameter in off.named_parameters():
            if name.startswith("geo_"):
                parameter.normal_(0, 0.3)
        on.load_state_dict(off.state_dict())
        e = off.geo_encoder((off.geo_refresh() - off.geo_shift) / off.geo_scale)
        # off: E047's logits, op for op
        old = off.geo_dict_query(e) @ off.geo_dict_key(off.geo_dict_table).T / off.geo_dict_log_tau.exp()
        assert torch.equal(off.geo_dict_logits(e), old)
        shift = torch.randn(1, e.shape[1], device=e.device) * 10              # a component every anchor shares
        scale = torch.rand(1, e.shape[1], device=e.device) + 0.5               # and a scale per dimension
        assert not torch.allclose(off.geo_dict_logits(e), off.geo_dict_logits(e + shift), atol=1e-3)
        assert torch.allclose(on.geo_dict_logits(e), on.geo_dict_logits(e * scale + shift), atol=1e-4)
        on.geo_dict_log_tau.fill_(0.5 * math.log(4))                           # the start: sqrt(d) times a cosine
        assert on.geo_dict_logits(e).abs().max() <= 2.0 + 1e-5
        on.geo_dict_log_tau.fill_(10.0)
        assert on.geo_dict_logits(e).abs().max() <= 32.0 + 1e-4                 # the scale stays below 32
        on.geo_dict_log_tau.fill_(0.3)
    on.eval()
    with torch.no_grad():
        bitstream = on.compress()
    assert sum(components(ledger(bitstream, on)).values()) == len(bitstream)
    assert on.geo_last_attention.shape == (on.anchor.shape[0], 8)
    decoded = CompressedGaussianModel(on.cfg).cuda()
    decoded.decompress(bitstream)                                              # the decoder's mean and spread are the same
    s_off = on.log_offset_coding_scale.exp() + 1e-8
    active = on.hard_offset_mask[:, :, None].expand_as(on.offset)
    assert ((decoded.offset - on.offset).abs()[active] <= 0.5 / s_off + 1e-4).all()
    s_scale = on.log_gaussian_scaling_coding_scale.exp() + 1e-8
    assert ((decoded.log_gaussian_scaling - on.log_gaussian_scaling).abs() <= 0.5 / s_scale + 1e-4).all()


def test_geo_pretraining_ties_the_block_and_keeps_each_scene_s_projection():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.config import TrainConfig
    from gsclab.models import shared_prior
    from gsclab.models.cosa_geo_pretrain import PretrainModel
    from gsclab.models.cosa_prior_pretrain import shared_optimiser

    geo = dict(geo_width=8, geo_scales=3, geo_dict_entries=8, geo_dict_dim=4, geo_dict_hidden=8)
    scenes = [_geo_model(seed=s, module="gsclab.models.cosa_geo_pretrain", **geo) for s in (0, 1)]
    assert all(isinstance(m, PretrainModel) for m in scenes)
    shared = shared_prior.tie(scenes)
    assert scenes[1].geo_encoder[0].weight is scenes[0].geo_encoder[0].weight
    assert scenes[1].geo_dict_table is scenes[0].geo_dict_table
    assert scenes[1].geo_project.weight is not scenes[0].geo_project.weight
    assert scenes[1].feat_context_entropy[0].weight is not scenes[0].feat_context_entropy[0].weight
    ids = frozenset(id(p) for p in shared)
    train_cfg = TrainConfig()
    for m in scenes:
        m.shared_ids = ids
        m.training_setup(train_cfg)
        m.train()
        assert not any(id(p) in ids for g in m.optimizer.param_groups for p in g["params"])
        assert any(p is m.geo_project.weight for g in m.optimizer.param_groups for p in g["params"])
        with torch.no_grad():
            m.geo_project.weight.normal_(0, 0.3)                   # off its zero start, so the block gets gradients
    optimiser = shared_optimiser(type("C", (), {"train": train_cfg})(), shared)
    for g in optimiser.param_groups:
        g["lr"] = 1e-3
    before = scenes[0].geo_encoder[0].weight.detach().clone()
    for m in scenes:
        summary, _ = m(100)
        (summary.feat_bits + summary.offset_bits + summary.anchor_latent_bits).backward()
        assert scenes[0].geo_encoder[0].weight.grad is not None and m.geo_project.weight.grad is not None
        m.optimizer.step(), m.optimizer.zero_grad(set_to_none=True)
        optimiser.step(), optimiser.zero_grad(set_to_none=True)
    assert not torch.equal(scenes[1].geo_encoder[0].weight, before)
    assert shared_prior.current_fingerprint(scenes[0]) == shared_prior.current_fingerprint(scenes[1])


def test_dictionary_use_compares_runs_and_a_run_against_a_pool(tmp_path):
    from gsclab.analysis import dictionary_use

    def run(name, weights):
        path = tmp_path / name
        path.mkdir()
        (path / "dict_usage.json").write_text(json.dumps({"mean_weight": weights}))
        return path

    a = run("a", [0.5, 0.5, 0.0, 0.0])
    b = run("b", [0.5, 0.0, 0.5, 0.0])
    c = run("c", [0.0, 0.0, 0.0, 1.0])
    o = dictionary_use.overlap([a, b, c])
    assert o["entries"] == 4 and o["runs"] == 3
    assert o["pairs_max"] == pytest.approx(0.5) and o["pairs_min"] == pytest.approx(0.0)
    assert o["used_by"] == {0: 0, 1: 3, 2: 1, 3: 0}          # entry 0 by a and b; 1, 2 and 3 by one run each
    assert o["pooled_effective"] == pytest.approx(math.exp(-sum(p * math.log(p) for p in (1 / 3, 1 / 6, 1 / 6, 1 / 3))))
    # a against the pool (b, c): pooled attention (0.25, 0, 0.25, 0.5); entries used by at least one of the two runs
    x = dictionary_use.against(a, [b, c])
    assert x["pooled"] == pytest.approx(math.sqrt(0.5 * 0.25))
    assert x["common_entries"] == 3 and x["common"] == pytest.approx(0.5)
    assert dictionary_use.against(a, [a])["pooled"] == pytest.approx(1.0)
    (tmp_path / "d").mkdir()
    assert dictionary_use.against(tmp_path / "d", [b, c]) is None and dictionary_use.overlap([a]) is None
    assert "残りの2シーン" in dictionary_use.overlap_line([a, b, c])


def test_pretraining_views_are_kept_as_uint8_and_come_back_as_cosa_s_floats_bit_for_bit():
    import numpy as np
    import torch
    from types import SimpleNamespace

    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import cosa_prior_pretrain

    k = np.random.default_rng(0).integers(0, 256, size=(24, 256, 3), dtype=np.uint8)
    k[0, :, 0] = np.arange(256)                                              # every 8-bit value
    cosa = (torch.from_numpy(k) / 255.0).permute(2, 0, 1).clamp(0.0, 1.0)     # COSA's PILtoTorch and Camera
    cosa *= torch.ones((1, 24, 256))
    cameras = [SimpleNamespace(original_image=cosa.clone()) for _ in range(2)]
    cosa_prior_pretrain.to_uint8(cameras)
    assert all(c.original_image.dtype == torch.uint8 for c in cameras)
    assert torch.equal(cameras[0].original_image, torch.from_numpy(k).permute(2, 0, 1))
    cosa_prior_pretrain.to_float(cameras)
    assert all(torch.equal(c.original_image.view(torch.int32), cosa.view(torch.int32)) for c in cameras)
    with pytest.raises(ValueError):                      # not k / 255 (e.g. masked by alpha): refused, not rounded
        cosa_prior_pretrain.to_uint8([SimpleNamespace(original_image=cosa * 0.5, image_name="masked")])
    cosa_prior_pretrain.release_heap()


def test_dl3dv_candidates_skip_e035_and_the_selection_takes_stages_in_order(tmp_path):
    from gsclab import dl3dv

    root = tmp_path / "DL3DV"
    names = [f"{i:02d}" + "0" * 62 for i in range(12)] + list(dl3dv.E035_SCENES)
    for n in names:
        (root / n).mkdir(parents=True)
    order = dl3dv.candidates(root)
    assert sorted(order) == sorted(names[:12]) and order == dl3dv.candidates(root)   # E035's eight left out, fixed
    stages = tmp_path / "stages"

    def stage(name, anchors=None):
        path = dl3dv.stage(stages, name)
        path.mkdir(parents=True)
        if anchors is None:
            (path.parent.parent / "failed").write_text("x")
        else:
            (path / "extra_params.pt").write_text("x")
            (path / "point_cloud.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                                                   b"property float x\nend_header\n" % anchors)

    assert dl3dv.select(stages, 3, root)[0] == order[0]
    stage(order[0], 1000)
    stage(order[1])                                    # its Scaffold-GS stage failed
    stage(order[2], dl3dv.MAX_ANCHORS + 1)             # too many anchors
    assert dl3dv.select(stages, 3, root)[0] == order[3]
    stage(order[3], 2000)
    stage(order[4], 3000)
    name, record = dl3dv.select(stages, 3, root)
    assert name is None and [a["scene"] for a in record["accepted"]] == [order[0], order[3], order[4]]
    assert [s["scene"] for s in record["skipped"]] == [order[1], order[2]]
    plan = dl3dv.pretraining_scenes(record, stages, tmp_path / "e041", root)
    assert len(plan["sources"]) == 9 and plan["sources"][:6] == [str(root / n) for n in dl3dv.E041_SCENES]
    assert plan["lambdas"] == ["0.0006", "0.002", "0.008"] * 3
    assert plan["scaffolds"][6] == str(dl3dv.stage(stages, order[0]))


def test_prior_calibration_starts_at_b0_and_finds_the_scale_and_centre_the_prior_gets_wrong():
    import torch

    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.probes import prior_calibration as pc

    d_mean, d_index = pc.Calibration(3, "K3")(torch.randn(5, 6))
    assert not d_mean.any() and not d_index.any()                         # every form starts at B0
    assert not pc.Calibration(3, "K1").mean_shift.requires_grad

    step = math.log(256.0 / 0.1) / 127                                     # ln(scale) per scale-index step
    wrong = math.log(1.5) / step                                           # B0's scale 1.5 times too narrow
    g = torch.Generator().manual_seed(0)
    n, sigma = 40_000, torch.tensor([2.0, 4.0, 8.0])
    folds, everyone = torch.arange(n) % 2, torch.ones(n, dtype=torch.bool)

    def stream(target):
        return {"target": target, "coded": torch.ones_like(target, dtype=torch.bool), "scale": 1.0,
                "mean0": torch.zeros_like(target), "index0": (torch.log(sigma / 1.5 / 0.1) / step).expand(n, -1).clone()}

    def saving(s, bits):                                                   # % of B0's bits
        return 100 * (1 - bits / pc.ch.element_bits(s["target"], s["mean0"], s["index0"]).sum().item())

    def oracle(s, centre):                                                 # the true centre and scale
        return saving(s, pc.ch.element_bits(s["target"], s["mean0"] + centre, s["index0"] + wrong).sum().item())

    narrow = stream(torch.randn(n, 3, generator=g) * sigma)
    bits, values = pc.calibrated(narrow, n, folds, everyone, "K1", pc.ch.STEPS)
    assert saving(narrow, bits) > oracle(narrow, 0.0) - 0.1 > 6.0          # about 7 % of the bits come back
    assert all(abs(v - wrong) < 1.0 for v in values["index_shift"]) and values["mean_shift"] == [0.0] * 3

    shifted = stream(torch.randn(n, 3, generator=g) * sigma + 3.0)          # and its centre 3 symbols off
    bits, values = pc.calibrated(shifted, n, folds, everyone, "K2", pc.ch.STEPS)
    assert saving(shifted, bits) > oracle(shifted, 3.0) - 0.5               # the bits near flat: not every
    assert all(abs(v - 3.0) < 0.3 for v in values["mean_shift"])           # scale shift comes all the way back


def test_transfer_probe_readings_follow_the_note_s_rules(tmp_path):
    """E055's block: rho = (reference - transferred) / (reference - SELF) over the lambda-0.002 targets, calibrated MS;
    no reading before S2 (both ways) and S4 are complete; the branch needs 0.2 % below the ledger and rho >= 1/2."""
    from gsclab.analysis import transfer_probe as tp

    def write(run, ledger, self_ms, moved):                  # moved: setting -> calibrated MS (raw 0.1 worse)
        heads = {"ms": self_ms, "me": self_ms + 0.2, "mc": self_ms - 0.1, "gs": 8.0, "gs_b0": 8.1, "ps": 3.5,
                 "ps_b0": 3.52, "fe": 50.0, "fe_b0": 50.05}
        report = {"run": run, "ledger_mask": ledger, "self": heads}
        for s, v in moved.items():
            cal = {"ms": v, "me": v + 0.2, "gs": 8.0, "ps": 3.5, "fe": 50.0}    # ME 0.2 above MS throughout
            report[s] = {"sources": [], **{k: x for h in cal for k, x in ((h, cal[h] + 0.1), (h + "_calibrated", cal[h]))}}
        (tmp_path / (run.replace("/", "__") + ".json")).write_text(json.dumps(report))

    moved = {"S1": 1.55, "S3": 2.6, "S4": 2.4}                # SELF saving 0.5: S1 keeps 0.9, S3 and S4 below 0
    for scene in tp.SCENES:
        for seed, exp in ((0, "E023"), (1, "E039")):
            write(f"{exp}/mipnerf360/{scene}/orbit_lmb0.002_rotsteps_seed{seed}", 2.0, 1.5,
                  {**moved, **({"S2": 1.6} if seed == 0 else {})})
    assert tp.readings(tp.reports(tmp_path)) == {}            # S2r missing
    assert "揃ってから読む" in tp.block(tp.reports(tmp_path))
    for scene in tp.SCENES:
        write(f"E055/mipnerf360/{scene}/orbit_lmb0.002_rotsteps_sg1_seed0", 2.0, 1.5, {"S2r": 1.7})
    rs = tp.reports(tmp_path)
    assert [r["reseeded"] for r in rs][-3:] == [True] * 3
    out = tp.readings(rs)
    assert out["rho"]["S1"] == pytest.approx(0.9) and out["rho"]["S2"] == pytest.approx(0.7)
    assert out["content"] and not out["gauge"] and not out["scenes"]
    assert out["branch"] == {"ms": False, "me": False}
    assert tp.summary(rs, "S1", "ms", calibrated=False)["rho"] == pytest.approx(0.7)
    text = tp.block(rs)
    assert "(ii) 中身の違い（S2が小さく、S3・S4が大きい）：成り立つ" in text and "R3：S4のMSの形" in text


def test_transfer_probe_zero_bias_table_keeps_its_starts_apart(tmp_path):
    """E055's GS/PS/FE again (--zero-bias): rho per start against the first report's B0, the share of heads kept at
    step 0, and the check against the first computation."""
    from gsclab.analysis import transfer_probe as tp

    main, again = tmp_path / "probe", tmp_path / "probe_zero_bias"
    main.mkdir(), again.mkdir()
    for scene in tp.SCENES:
        for seed, exp in ((0, "E023"), (1, "E039")):
            run = f"{exp}/mipnerf360/{scene}/orbit_lmb0.002_rotsteps_seed{seed}"
            first = {h: v for h in ("gs", "ps", "fe") for v in [3.0]}
            report = {"run": run, "ledger_mask": 2.0,
                      "self": {"ms": 1.5, "me": 1.6, "mc": 1.4, **first, **{h + "_b0": 3.2 for h in first}},
                      "S1": {"sources": [], **{k: x for h in first for k, x in ((h, 3.3), (h + "_calibrated", 3.25))}}}
            (main / (run.replace("/", "__") + ".json")).write_text(json.dumps(report))
            zb = {"run": run,
                  "self": {"b0": {h: 3.0 for h in first}, "b0_steps": {h: [100, 0] for h in first},
                           "e034": {h: 3.0 for h in first}, "e034_steps": {h: [0, 0] for h in first}},
                  "S1": {"sources": [], "b0": {k: x for h in first for k, x in ((h, 3.12), (h + "_calibrated", 3.1))},
                         "b0_steps": {h: [200] for h in first},
                         "e034": {k: x for h in first for k, x in ((h, 3.3), (h + "_calibrated", 3.25 + 1e-4))},
                         "e034_steps": {h: [0] for h in first}}}
            (again / (run.replace("/", "__") + ".json")).write_text(json.dumps(zb))
    rs, zb = tp.reports(main), tp.zero_bias_reports(again)
    s = tp.zero_bias_summary(rs, zb, "S1", "gs", tp.MAIN_LAMBDA)
    assert s["n"] == 6 and s["reference"] == pytest.approx(3.2)
    assert s["b0"]["rho"] == pytest.approx(0.5) and s["e034"]["rho"] == pytest.approx(-0.25 - 5e-4)
    assert s["b0"]["start_kept"] == 0.0 and s["e034"]["start_kept"] == 1.0
    assert tp.zero_bias_summary(rs, zb, "self", "fe", None)["b0"]["start_kept"] == 0.5
    assert tp.zero_bias_check(rs, zb) == pytest.approx(1e-4)
    text = tp.block(rs, zb)
    assert "| S1 codecのseed違い | GS Gaussのスケール | 0.002 | 6 | 3.200 | 3.000 / 3.000 | 3.120 / 3.300 " in text
    assert "最大でファイルの0.0001%" in text


def test_mask_coder_round_trip_and_its_bytes_follow_the_ideal_length():
    """gsclab.maskcoder: every head form decodes the mask it coded; its rANS bytes are the ideal length (+ a little);
    fp16 parameters pack and unpack; the autoregression sees only earlier slots."""
    import torch
    from gsclab import maskcoder as mc

    torch.manual_seed(0)
    n, k = 6000, 10
    width = 1 + mc.SLOT_NUMBERS * k + 3
    x = torch.randn(n, width, device="cuda")
    w = torch.randn(k, width, device="cuda") * 0.3
    m = torch.zeros(n, k, device="cuda")
    for slot in range(k):                                             # each bit leans on the one before it
        logit = x @ w[slot] + (1.5 * m[:, slot - 1] if slot else 0.0)
        m[:, slot] = (torch.rand(n, device="cuda") < torch.sigmoid(logit)).float()
    flat = mc.lower(torch.arange(1.0, k * (k - 1) // 2 + 1), k)
    assert torch.equal(flat.triu(), torch.zeros(k, k)) and flat[k - 1, k - 2] == k * (k - 1) // 2
    sizes = {}
    for form in (mc.SLOT_LOGISTIC, mc.LOGISTIC):
        params = mc.fit(form, x, m)
        assert sum(p.numel() for p in params) == mc.parameter_count(form, k, width)
        data = mc.pack(params)
        assert len(data) == 2 * mc.parameter_count(form, k, width)
        assert all(torch.equal(a, b) for a, b in zip(params, mc.unpack(data, form, k, width, "cuda")))
        stream = mc.encode(form, params, x, m)
        assert torch.equal(mc.decode(form, params, x, stream, k), m.bool())
        ideal = mc.ideal_bits(form, params, x, m) / 8
        assert ideal <= len(stream) <= ideal * 1.01 + 16
        sizes[form] = len(stream)
    assert sizes[mc.LOGISTIC] < sizes[mc.SLOT_LOGISTIC] < n * k / 8          # all of x helps; both beat 1 bit/slot


def _ffmask_model_with_random_state(n=400, seed=0, module="gsclab.models.cosa_orbit_ffmask", **extra):
    import importlib

    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.space_filling_curves import morton_encode_magicbits

    arm = importlib.import_module(module)
    torch.manual_seed(seed)
    model = arm.CompressedGaussianModel(arm.ModelConfig(orbit_rotation=True, orbit_channel_steps=True, **extra)).cuda()
    k, c = model.cfg.n_offsets, model.cfg.anchor_feat_channels
    flat = torch.randperm(40 ** 3)[:n].cuda()
    coords = torch.stack((flat // 1600, (flat // 40) % 40, flat % 40), 1).to(torch.int32)
    coords = coords[torch.argsort(morton_encode_magicbits(coords, inverse=True))].contiguous()
    with torch.no_grad():
        model.origin = torch.zeros(3, dtype=torch.int32, device="cuda")
        model.coord_shape = coords.amax(0) + 1
        model.anchor_coords = coords
        model.set_anchor(coords.float() * model.anchor_grid_size)
        model.anchor_feat = torch.nn.Parameter(torch.randn(n, c, device="cuda"))
        model.offset = torch.nn.Parameter(torch.randn(n, k, 3, device="cuda") * 0.3)
        model.offset_mask_logits = torch.nn.Parameter(torch.randn(n, k, device="cuda"))
        model.hard_offset_mask = model.anchor_feat[:, :k] + 0.3 * torch.randn(n, k, device="cuda") > 0
        model.log_position_scaling = torch.nn.Parameter(torch.randn(n, 1, device="cuda") * 0.2 - 3)
        model.log_gaussian_scaling = torch.nn.Parameter(torch.randn(n, 3, device="cuda") * 0.2 - 3)
        model.anchor_latents = torch.nn.Parameter(torch.randn(n, model.cfg.anchor_latent_channels, device="cuda"))
        model.orbit_generator.normal_(0, 0.1)
        model.orbit_log_channel_scale.normal_(0, 0.2)
        model.initialize_anchor_buffers()
        model.anchor_coord_bitstream = model.encode_anchor_coord()
    return model


def test_features_first_container_decodes_what_cosa_decodes_and_the_ledger_counts_the_head():
    """gsclab.models.features_first_mask on O3: for every form, the transcoded container decodes (features first)
    to exactly what COSA's decoder makes of O3's container; every other stream is kept byte for byte; the ledger's
    mask_head is the form byte and its side information; compress() keeps the form with the fewest bytes."""
    import torch
    from gsclab import maskcoder as mc
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()                     # before cosa_orbit (the test failed when it ran first)
    from gsclab.models import cosa_orbit
    from gsclab.models.features_first_mask import FloatModel, decoded_state, side_bytes, split, transcode

    model = _ffmask_model_with_random_state()
    model.eval()
    arm = type(model)
    with torch.no_grad():
        official = cosa_orbit.CompressedGaussianModel.compress(model)
    reference = arm(model.cfg).cuda()
    FloatModel.decompress(reference, official)
    expected = decoded_state(reference)
    old = split(reference, official, ours=False)
    sizes = {}
    for form in mc.FORMS:
        new, report = transcode(arm, model.cfg, official, "cuda", forms=(form,))
        decoded = arm(model.cfg).cuda()
        decoded.decompress(new)
        got = decoded_state(decoded)
        assert all(torch.equal(expected[name], got[name]) for name in expected), form
        parts = split(decoded, new, ours=True)
        assert parts["form"] == form and parts["head"] == old["head"]
        assert all(a == b for i, (a, b) in enumerate(zip(old["streams"], parts["streams"])) if i != old["mask_index"])
        counted = ledger(new, decoded)
        assert counted["mask_head"] == 1 + side_bytes(form, model.cfg.n_offsets)
        assert sum(components(counted).values()) == len(new) == report["bytes"]
        sizes[form] = len(new)
    assert sizes[mc.TABLE] == len(official) + 1
    with torch.no_grad():
        assert model.compress() == transcode(arm, model.cfg, official, "cuda")[0]
    assert len(model.compress()) == min(sizes.values())


def test_mask_head_verdicts_follow_the_note_s_rules(monkeypatch):
    """E056's block: H56 needs the seed-1 mean and the 18-run mean <= -0.2 % and every check; the matched-size dB of
    a smaller file with the same PSNR is positive."""
    from gsclab.analysis import mask_head as mh

    def fake_report(change, run, good=True):
        ledger = {"feat": 900_000, "mask_head": 1991, "total": 0}
        old = int(curve[str(run).split("lmb")[1].split("_")[0]]["bytes"])
        new = round(old * (1 + change / 100))
        ledger["feat"] += new - sum(v for k, v in ledger.items() if k != "total")
        ledger["total"] = new
        return {"official_bytes": old, "bytes": new, "ledger": ledger, "other_streams_identical": True,
                "decode_check": {"mask": good, "anchor_feat": True}, "form": "logistic", "official_mask_bytes": 20000,
                "forms": {"logistic": {"mask_bytes": 20000 + new - old}}}

    changes = {}
    monkeypatch.setattr(mh, "report_of", lambda run: changes.get(str(run)))
    curve = {lam: {"bytes": b, "PSNR": p} for lam, b, p in (("0.0006", 5e6, 32.0), ("0.002", 3e6, 31.0),
                                                              ("0.008", 1e6, 29.0))}
    monkeypatch.setattr(mh, "point", lambda run: dict(curve[str(run).split("lmb")[1].split("_")[0]]))
    for seed in (0, 1):
        for scene in mh.SCENES:
            for lam in mh.LAMBDAS:
                run = mh.source("A", scene, lam, seed)
                changes[str(run)] = fake_report(-0.5 if seed == 1 else -0.05, run)
    assert mh.verdict("B") is None
    v = mh.verdict("A")
    assert v["means"]["seed 1"] == pytest.approx(-0.5, abs=1e-3) and v["means"]["all"] == pytest.approx(-0.275, abs=1e-3)
    assert v["checks"] and v["holds"]
    run = mh.source("A", "counter", "0.002", 0)
    changes[str(run)] = fake_report(-0.05, run, good=False)
    assert not mh.verdict("A")["holds"]                                   # one failed decode check fails H56
    for seed in (0, 1):
        for scene in mh.SCENES:
            for lam in mh.LAMBDAS:
                run = mh.source("B", scene, lam, seed)
                changes[str(run)] = fake_report(-0.1, run)
    assert not mh.verdict("B")["holds"]                                   # -0.1 % is not enough
    b = mh.bd("B")
    assert b["bd_rate_mean"] == pytest.approx(-0.1, abs=0.01) and b["matched"]["mean"] > 0
    text = mh.block()
    assert "**H56：不成立**" in text and "**H56-B：不成立**" in text


def _surface_coords(n=6000, seed=0, scale=400):
    """Morton-sorted integer coordinates of points near a sphere (a surface, as anchors are)."""
    import numpy as np
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.space_filling_curves import morton_encode_magicbits

    g = np.random.default_rng(seed)
    v = g.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    c = np.unique(np.round((v * 0.5 + 0.5) * scale + 5 + g.normal(scale=0.7, size=(n, 3))).astype(np.int64), axis=0)
    c = torch.from_numpy(c.astype(np.int32))
    return c[torch.argsort(morton_encode_magicbits(c, inverse=True))].contiguous()


def test_geometry_coder_round_trip_beats_cosa_on_a_surface_and_keeps_cosa_s_order():
    """gsclab.geomcoder: the decoded coordinates are COSA's decoder's (values and order); on a surface the context
    model codes them in fewer bytes than COSA's octree; the context features never read an unknown bit."""
    import numpy as np
    import torch
    from gsclab import geomcoder as gc

    coords = _surface_coords()                                    # (makes COSA importable)
    from scaffold_codec.octree import decode_anchor_coord, encode_anchor_coord
    official = encode_anchor_coord(coords, 64)
    assert torch.equal(decode_anchor_coord(official), coords)
    data, report = gc.encode(coords, 64)
    assert torch.equal(gc.decode(data), coords)
    assert len(data) < len(official) and report["weight_bytes"] == 2 * gc.PARAMETERS
    lv, _ = gc.levels(coords.numpy(), 64)
    nodes, occ = lv[-1]
    level = gc.Level(nodes, 0)
    rng = np.random.default_rng(1)
    for c, bit, rows in list(gc.batches(level))[::7]:
        known = np.where(level.cls < c, occ, np.where(level.cls == c, occ & ((1 << bit) - 1), 0))
        noise = np.where(level.cls > c, rng.integers(0, 256, level.n), 0)
        noise |= np.where(level.cls == c, occ & ~((1 << bit) - 1) & 0xFF, 0)
        assert np.array_equal(level.features(rows, bit, known), level.features(rows, bit, known | noise))


def test_context_octree_container_round_trip_with_the_mask_coder_and_the_ledger():
    """gsclab.models.cosa_orbit_side: compress() writes the geometry stream with its form byte and the features-first
    mask; decompress() gives back COSA's decoded values; the ledger covers the file."""
    import torch
    from gsclab.bitstream import components, ledger
    from gsclab.models import cosa_orbit_side as side
    from gsclab.models.features_first_mask import split

    model = _ffmask_model_with_random_state(n=3000, module="gsclab.models.cosa_orbit_side")
    model.eval()
    with torch.no_grad():
        data = model.compress()
    decoded = side.CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(data)
    assert torch.equal(decoded.anchor_coords.cpu(), model.anchor_coords.cpu())
    assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
    parts = split(decoded, data, ours=True)
    assert parts["streams"][0][0] in (0, 1)
    assert sum(components(ledger(data, decoded)).values()) == len(data)


def test_geom_context_verdicts_follow_the_note_s_rules(monkeypatch):
    """E057's block: the same rules as E056 (-0.2 % on the seed-1 mean and the 18-run mean, every check), with the
    combined change (E056's mask coder too) described."""
    from gsclab.analysis import geom_context as gx

    sizes = {"0.0006": 5_000_000, "0.002": 3_000_000, "0.008": 1_000_000}

    def fake(run, change, good=True):
        old = sizes[str(run).split("lmb")[1].split("_")[0]]
        new = round(old * (1 + change / 100))
        ledger = {"geom": 200_000 + new - old, "feat": old - 200_000, "total": new}
        return {"official_total": old, "bytes": new, "official_bytes": 200_000, "context_bytes": 200_000 + new - old - 1,
                "form": "context", "ledger": ledger, "other_parts_identical": True,
                "decode_check": {"anchor": good}, "with_mask": {"bytes": new - old // 200}}

    reports = {}
    monkeypatch.setattr(gx, "report_of", lambda run: reports.get(str(run)))
    monkeypatch.setattr(gx, "point", lambda run: {"bytes": sizes[str(run).split("lmb")[1].split("_")[0]],
                                                    "PSNR": {"0.0006": 32.0, "0.002": 31.0, "0.008": 29.0}[
                                                        str(run).split("lmb")[1].split("_")[0]]})
    for seed in (0, 1):
        for scene in gx.SCENES:
            for lam in gx.LAMBDAS:
                run = gx.source("A", scene, lam, seed)
                reports[str(run)] = fake(run, -0.4)
    v = gx.verdict("A")
    assert v["holds"] and v["means"]["seed 1"] == pytest.approx(-0.4, abs=1e-3)
    text = gx.block()
    assert "**H57：成立**" in text and "E056のmaskの符号化と合わせた変化の平均 -0.900%" in text


def test_quantised_networks_container_training_view_and_ledger():
    """gsclab.models.cosa_orbit_qnet: network_bits=16 is O3 bit for bit; with 8 and 4 bits the container holds integer
    weights with fp16 row scales, the decoder gets exactly the encoder's networks and attributes, the ledger counts the
    smaller networks, the training view of a folded render layer is what the container holds once folded, and
    quantising a dequantised weight again changes nothing."""
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models import cosa_orbit_qnet as qn
    from gsclab.models import quantized_networks as qw

    sizes = {}
    for bits in (16, 8, 4):
        model = _ffmask_model_with_random_state(n=500, module="gsclab.models.cosa_orbit_qnet", network_bits=bits)
        model.eval()
        if bits == 8:                                                  # the training view of a folded layer
            w = model.mlp_opacity[0].weight
            view = model.effective_weight("mlp_opacity.0", w).detach()
            q, d = model.orbit_q(), model.feat_coding_scales() / (model.log_feat_coding_scale.exp() + 1e-8)
            c = model.cfg.anchor_feat_channels
            folded = torch.cat([w[:, :c] @ q.T / d, w[:, c:]], 1)
            qi, s = qw.quantise(folded, 8)
            assert torch.allclose(torch.cat([view[:, :c] @ q.T / d, view[:, c:]], 1), qi * s, atol=1e-5)
            assert torch.equal(qw.fake(qi * s, 8), qi * s)              # idempotent
        with torch.no_grad():
            data = model.compress()
            if bits == 16:                                             # the same random state as plain O3
                plain = _ffmask_model_with_random_state(n=500, module="gsclab.models.cosa_orbit")
                plain.eval()
                assert plain.compress() == data
        decoded = qn.CompressedGaussianModel(model.cfg).cuda()
        decoded.decompress(data)
        with torch.no_grad():                                          # the decoder's networks are the folded ones
            saved = [x.detach().clone() for x in model.folded_tensors()]
            model.fold_gauge()
            for (n1, p1), (n2, p2) in zip(model.coded_model_parameters(), decoded.coded_model_parameters()):
                if bits != 16 and n1 in model.quantised_names:
                    qi, s = qw.quantise(p1, bits)
                    expected = qi * s
                else:
                    expected = p1.detach().half().float()
                assert torch.equal(expected.cpu(), p2.detach().float().cpu()), n1
            for x, v in zip(model.folded_tensors(), saved):
                x.copy_(v)
        assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
        counted = ledger(data, decoded)
        assert sum(components(counted).values()) == len(data)
        sizes[bits] = counted["entropy_model"] + counted["render_mlp"]
    assert sizes[16] > 1.8 * sizes[8] > 1.8 * 1.6 * sizes[4]


def test_snapped_coordinates_round_trip_and_the_snapped_container():
    """gsclab.snapcoder: the decoded coordinates are the snapped ones (alone anchors at their cell's centre, the
    others exact), in COSA's order, for L = 1 and 2; gsclab.models.context_octree.snap on a model: its anchors are
    where the decoder puts them, its Gaussian positions are unchanged (offsets compensated), and the side codec's
    container decodes to them with the ledger covering the file."""
    import torch
    from gsclab import snapcoder as sc
    from gsclab.bitstream import components, ledger

    coords = _surface_coords(n=4000, scale=200)
    for levels in (1, 2):
        data, report = sc.encode(coords, levels, 64)
        want = torch.from_numpy(sc.snapped(coords.numpy(), levels))
        assert torch.equal(sc.decode(data), want)
        assert 0.0 < report["alone_fraction"] < 1.0
    from gsclab.models import cosa_orbit, cosa_orbit_side as side
    from gsclab.models.context_octree import snap
    from gsclab.models.features_first_mask import FloatModel, decoded_state, transcode

    model = _ffmask_model_with_random_state(n=3000, module="gsclab.models.cosa_orbit_side")
    model.eval()
    with torch.no_grad():
        before = model.anchor[:, None] + model.offset * model.log_position_scaling.exp()[:, :, None]
        info = snap(model, 1)
        after = model.anchor[:, None] + model.offset * model.log_position_scaling.exp()[:, :, None]
        assert torch.allclose(before, after, atol=1e-5) and info["largest_shift_voxels"] <= 0.5 + 1e-4
        official = cosa_orbit.CompressedGaussianModel.compress(model)
    new, _ = transcode(side.CompressedGaussianModel, model.cfg, official, "cuda")
    decoded = side.CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(new)
    assert torch.equal(decoded.anchor, model.anchor)
    reference = side.CompressedGaussianModel(model.cfg).cuda()
    FloatModel.decompress(reference, official)
    assert all(torch.equal(a, b) for a, b in zip(decoded_state(reference).values(), decoded_state(decoded).values()))
    assert sum(components(ledger(new, decoded)).values()) == len(new)


def test_reco_posthoc_fit_standardises_in_fp16_fits_the_ridge_and_spends_the_target_bits():
    import torch
    from gsclab import reco_recode as rr

    g = torch.Generator().manual_seed(0)
    f = torch.randn(5000, 4, generator=g, dtype=torch.float64) * torch.tensor([1.0, 3.0, 0.2, 7.0]) + 2.0
    mean, scale = rr.standardiser(f)
    assert torch.equal(mean, mean.half().float()) and torch.equal(scale, scale.half().float())   # what fp16 carries
    assert torch.allclose(mean.double(), f.mean(0), rtol=1e-3) and torch.allclose(scale.double(), f.std(0), rtol=1e-3)
    x = ((f - mean.double()) / scale.double())
    design = torch.cat([x, x.square(), torch.ones_like(x[:, :1])], 1)
    truth = torch.linspace(-0.5, 0.5, design.shape[1], dtype=torch.float64)
    y = design @ truth + 0.01 * torch.randn(5000, generator=g, dtype=torch.float64)
    fit = torch.rand(5000, generator=g) < 0.7
    coef = rr.ridge(design, y, fit, penalty=1e-8)
    assert torch.allclose(coef, truth, atol=5e-3)
    assert rr.r_squared(y, design @ coef, fit) > 0.99
    count = torch.randint(1, 5, (5000,), generator=g).double()
    prediction = design @ coef
    w, b = rr.head_from_fit(coef, prediction, count, fit, alpha=0.5)
    m = (count[fit] * prediction[fit]).sum() / count[fit].sum()
    assert torch.allclose(design[:, :-1] @ w + b, 0.25 * (prediction - m))   # l = alpha/2 (y_hat - m)
    # the shift: the largest beta whose bits stay at most the target, under a rate falling with the step factor
    elements = {"a": {"x": torch.zeros(300), "anchor": torch.arange(300) % 100},
                "b": {"x": torch.zeros(50), "anchor": torch.arange(50)}}
    per_anchor = {"a": torch.linspace(-1, 1, 100), "b": torch.linspace(0, 0.5, 100)}
    rate = lambda e, ell: 10.0 + ell * 3.0                                     # noqa: E731 (bits grow with finer steps)
    beta = rr.solve_shift(elements, per_anchor, target_bits=3600.0, rate=rate)
    spent = sum(float(rate(e, per_anchor[s][e["anchor"]] + beta).sum()) for s, e in elements.items())
    assert spent <= 3600.0 and 3600.0 - spent < 1e-6 * 3600


def test_reco_posthoc_zero_head_is_o3_bit_for_bit_and_off_is_orbit_t():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.entropy import IndexedGaussianCoder
    from gsclab.models import cosa_orbit
    from gsclab.models.cosa_reco_posthoc import CompressedGaussianModel, ModelConfig

    off = CompressedGaussianModel(ModelConfig())
    assert not off.reco_steps_active and isinstance(off.gaussian_coder_class(4), IndexedGaussianCoder)
    assert ([n for n, _ in off.coded_model_parameters()]
            == [n for n, _ in cosa_orbit.CompressedGaussianModel(cosa_orbit.ModelConfig()).coded_model_parameters()])
    streams = ["offset", "gaussian_scaling", "feat"]
    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit", **orbit)
    recop = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_posthoc", reco_step_streams=streams, **orbit)
    with torch.no_grad():
        for m in (base, recop):
            m.orbit_generator.copy_(torch.randn(m.orbit_generator.shape, device="cuda",
                                                generator=torch.Generator("cuda").manual_seed(1)) * 0.3)
            m.orbit_log_channel_scale.copy_(torch.linspace(-0.5, 0.5, len(m.orbit_log_channel_scale), device="cuda"))
        recop.load_state_dict(base.state_dict(), strict=False)            # same networks; the head stays at zero
    base.eval(), recop.eval()
    with torch.no_grad():
        a, b = base.compress(), recop.compress()
    head = sum(p.numel() for p in recop.reco_head_parameters()) * 2       # fp16 head in the model state
    assert head == 2 * (26 + 26 + 3 * 52 + 3 + 1)
    assert len(b) == len(a) + head
    assert torch.all(recop._reco_log_steps == 0)
    tail = len(a) - base.coded_model_bits() // 8 - 64                     # the header is < 64 bytes
    assert b[-tail:] == a[-tail:]


def test_reco_posthoc_roundtrip_derives_the_encoder_s_steps_from_the_decoded_inputs():
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab.models.cosa_reco_posthoc import CompressedGaussianModel

    streams = ["offset", "gaussian_scaling", "feat"]
    model = _orbit_gl_model_with_random_state(n=400, module="gsclab.models.cosa_reco_posthoc", reco_step_streams=streams,
                                              orbit_rotation=True, orbit_channel_steps=True)
    model.eval()
    with torch.no_grad():
        model.orbit_generator.normal_(0, 0.3)
        model.orbit_log_channel_scale.normal_(0, 0.4)
        model.log_offset_coding_scale.fill_(3.0)
        model.log_gaussian_scaling_coding_scale.fill_(3.0)
        context, lps, active = model.encoder_head_inputs()
        f = torch.cat([context.float(), lps.float(), active.float()[:, None]], 1)
        g = torch.Generator("cuda").manual_seed(3)
        weight = torch.randn(3, 2 * f.shape[1], device="cuda", generator=g) * 0.3
        weight[:, f.shape[1] - 1] = torch.tensor([0.8, -0.6, 0.5], device="cuda")     # the active count matters
        weight[:, f.shape[1] - 2] = torch.tensor([-0.5, 0.7, 0.4], device="cuda")     # and the position scaling
        model.set_reco_head(f.mean(0), f.std(0), weight, torch.tensor([0.1, -0.2, 0.0]), -0.05)
        q = model.orbit_q()
        s0 = model.log_feat_coding_scale.exp() + 1e-8
        folded = (model.anchor_feat @ q.T) * (model.feat_coding_scales() / s0)  # what Orbit's fold codes
        bitstream = model.compress()
        log_steps = model._reco_log_steps.clone()
        # the encoder's inputs, read again, give the factors compress() used (the tool fits and searches with them)
        assert torch.equal(model.reco_log_steps(*model.encoder_head_inputs()), log_steps)
    assert log_steps.std(0).min() > 0.05 and (log_steps.abs() > 0.5).any()
    decoded = CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(bitstream)
    assert torch.equal(decoded._reco_log_steps, log_steps)               # the decoder derives the same factors
    assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask)
    gain = log_steps.exp()
    tol = 1e-4
    assert ((decoded.anchor_feat - folded).abs() <= 0.5 / (s0 * gain[:, 2, None]) + tol).all()
    s_gs = model.log_gaussian_scaling_coding_scale.exp() + 1e-8
    assert ((decoded.log_gaussian_scaling - model.log_gaussian_scaling).abs() <= 0.5 / (s_gs * gain[:, 1, None]) + tol).all()
    s_off = model.log_offset_coding_scale.exp() + 1e-8
    active_slots = model.hard_offset_mask[:, :, None].expand_as(model.offset)
    bound = (0.5 / (s_off * gain[:, 0, None, None])).expand_as(model.offset)
    assert ((decoded.offset - model.offset).abs()[active_slots] <= bound[active_slots] + tol).all()
    parts = ledger(bitstream, decoded)
    assert sum(components(parts).values()) == len(bitstream)


def test_rdoq_picks_the_nearest_symbol_without_a_rate_and_the_cheapest_without_a_sensitivity():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.probes import rdoq as rq
    from gsclab.probes.coder_rate import symbol_bits

    g = torch.Generator().manual_seed(0)
    n = 4000
    e = {"x": torch.randn(n, generator=g) * 3.0, "mean": torch.randn(n, generator=g) * 0.5,
         "index": torch.randint(10, 90, (n,), generator=g).float(), "scale": torch.tensor(2.0)}
    log_step = torch.randn(n, generator=g) * 0.3
    w = torch.rand(n, generator=g) + 0.1
    q0, level0, x0 = rq.nearest(e, log_step)
    r = (e["x"] - e["mean"]) * e["scale"] * log_step.exp()
    clear = ((r - r.floor()) - 0.5).abs() > 1e-3                      # no ties at a half
    for form in ("2", "3"):
        q, level, x = rq.rdoq(e, log_step, w, 0.0, form)             # no rate: the nearest symbol
        assert torch.equal(q[clear], q0[clear]) and torch.equal(level, level0)
        q, _, x = rq.rdoq(e, log_step, torch.zeros(n), 1.0, form)    # no sensitivity: the cheapest candidate
        assert (symbol_bits(q, level0) <= symbol_bits(q0, level0) + 1e-9).all()
        assert torch.allclose(x, e["mean"] + q / (e["scale"] * log_step.exp()))
    q3, _, _ = rq.rdoq(e, log_step, w, 5.0, "3")
    q2, _, _ = rq.rdoq(e, log_step, w, 5.0, "2")
    assert (q3 == 0).sum() >= (q2 == 0).sum()                       # the zero candidate can only add zeros


def test_stack_decodes_the_encoder_s_steps_in_both_orders_with_mask_free_feature_factors():
    import pytest
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab import maskcoder as mc
    from gsclab.models import cosa_reco_posthoc
    from gsclab.models.cosa_stack import CompressedGaussianModel
    from gsclab.models.features_first_mask import transcode

    streams = ["offset", "gaussian_scaling", "feat"]
    model = _ffmask_model_with_random_state(n=3000, module="gsclab.models.cosa_stack", reco_step_streams=streams,
                                            reco_step_mask_free=["feat"])   # E057's coder needs a few thousand
    model.eval()
    with torch.no_grad():
        model.log_offset_coding_scale.fill_(3.0)
        model.log_gaussian_scaling_coding_scale.fill_(3.0)
        context, lps, active = model.encoder_head_inputs()
        f = torch.cat([context.float(), lps.float(), active.float()[:, None]], 1)
        inputs = f.shape[1]
        weight = torch.randn(3, 2 * inputs, device="cuda", generator=torch.Generator("cuda").manual_seed(5)) * 0.3
        weight[:, inputs - 1] = torch.tensor([0.8, -0.6, 0.0], device="cuda")     # offsets, scaling weigh the count
        weight[2, [inputs - 1, 2 * inputs - 1]] = 0.0                              # the features do not
        model.set_reco_head(f.mean(0), f.std(0), weight, torch.tensor([0.1, -0.2, 0.0]), -0.05)
        official = cosa_reco_posthoc.CompressedGaussianModel.compress(model)   # COSA's order, with steps
        steps = model._reco_log_steps.clone()
    assert steps.std(0).min() > 0.05
    for form in mc.FORMS:                                          # the table (COSA's order) and both head forms
        new, report = transcode(CompressedGaussianModel, model.cfg, official, "cuda", forms=(form,))
        decoded = CompressedGaussianModel(model.cfg).cuda()
        decoded.decompress(new)
        assert torch.equal(decoded._reco_log_steps, steps), form    # the same factors, features first or not
        assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask), form
        gain = steps.exp()
        s_gs = model.log_gaussian_scaling_coding_scale.exp() + 1e-8
        assert ((decoded.log_gaussian_scaling - model.log_gaussian_scaling).abs()
                <= 0.5 / (s_gs * gain[:, 1, None]) + 1e-4).all(), form
        assert sum(components(ledger(new, decoded)).values()) == len(new), form
    with torch.no_grad():                                          # a feature row that weighs the count is refused
        model.reco_step_weight[2, inputs - 1] = 0.5
        official = cosa_reco_posthoc.CompressedGaussianModel.compress(model)
    new, _ = transcode(CompressedGaussianModel, model.cfg, official, "cuda", forms=(mc.LOGISTIC,))
    with pytest.raises(AssertionError):
        CompressedGaussianModel(model.cfg).cuda().decompress(new)


def test_reco_predictors_neighbour_means_average_the_occupied_grid_neighbours():
    import torch
    from gsclab.probes.reco_predictors import neighbour_means

    g = torch.Generator().manual_seed(0)
    flat = torch.randperm(12 ** 3, generator=g)[:600]
    coords = torch.stack((flat // 144, (flat // 12) % 12, flat % 12), 1).to(torch.int32) + 5
    x = torch.randn(600, 4, generator=g)
    mean, count = neighbour_means(coords, x)
    where = {tuple(c.tolist()): i for i, c in enumerate(coords)}
    for i in range(0, 600, 37):                                   # brute force on a sample
        c = coords[i].tolist()
        found = [where[(c[0] + a, c[1] + b, c[2] + d)] for a in (-1, 0, 1) for b in (-1, 0, 1) for d in (-1, 0, 1)
                 if (a, b, d) != (0, 0, 0) and (c[0] + a, c[1] + b, c[2] + d) in where]
        assert int(count[i]) == len(found)
        want = x[found].mean(0) if found else torch.zeros(4)
        assert torch.allclose(mean[i], want, atol=1e-6)


def test_reco_mlp_head_at_zero_is_o3_and_the_stack_decodes_its_factors_in_both_orders():
    import pytest
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab import maskcoder as mc
    from gsclab.models import cosa_orbit, cosa_reco_posthoc
    from gsclab.models.cosa_reco_posthoc import neighbour_means
    from gsclab.models.cosa_stack import CompressedGaussianModel
    from gsclab.models.features_first_mask import transcode

    streams = ["offset", "gaussian_scaling", "feat"]
    mlp = {"reco_step_head": "mlp", "reco_step_neighbours": True, "reco_step_hidden": 16}
    # zero head: O3's streams bit for bit
    orbit = {"orbit_rotation": True, "orbit_channel_steps": True}
    base = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_orbit", **orbit)
    zero = _orbit_gl_model_with_random_state(module="gsclab.models.cosa_reco_posthoc", reco_step_streams=streams,
                                             **orbit, **mlp)
    with torch.no_grad():
        zero.load_state_dict(base.state_dict(), strict=False)
    base.eval(), zero.eval()
    with torch.no_grad():
        a, b = base.compress(), zero.compress()
    head = sum(p.numel() for p in zero.reco_head_parameters()) * 2
    assert head == 2 * (26 + 26 + 2 + 3 * 16 * 53 + 3 * 16 + 3 * 16 + 3 + 1)
    assert len(b) == len(a) + head and torch.all(zero._reco_log_steps == 0)
    tail = len(a) - base.coded_model_bits() // 8 - 64
    assert b[-tail:] == a[-tail:]

    # the stack with a random MLP head (the feature MLP blind to the mask's columns)
    model = _ffmask_model_with_random_state(n=3000, module="gsclab.models.cosa_stack", reco_step_streams=streams,
                                            reco_step_mask_free=["feat"], **mlp)
    model.eval()
    g = torch.Generator("cuda").manual_seed(7)
    with torch.no_grad():
        model.log_offset_coding_scale.fill_(3.0)
        model.log_gaussian_scaling_coding_scale.fill_(3.0)
        context, lps, active = model.encoder_head_inputs()
        f = torch.cat([context.float(), lps.float(), active.float()[:, None]], 1)
        _, count = neighbour_means(model.anchor_coords, f)
        width = model.reco_mlp_inputs
        w1 = torch.randn(3, 16, width, device="cuda", generator=g) * 0.3
        w1[2][:, model.reco_mask_columns()] = 0.0
        model.set_reco_head(f.mean(0), f.std(0), count.mean(), count.std(), w1,
                            torch.randn(3, 16, device="cuda", generator=g) * 0.3,
                            torch.randn(3, 16, device="cuda", generator=g) * 0.5, torch.zeros(3), 0.05)
        official = cosa_reco_posthoc.CompressedGaussianModel.compress(model)
        steps = model._reco_log_steps.clone()
    assert steps.std(0).min() > 0.05 and model.reco_mask_columns() == [25, 51]
    for form in mc.FORMS:
        new, _ = transcode(CompressedGaussianModel, model.cfg, official, "cuda", forms=(form,))
        decoded = CompressedGaussianModel(model.cfg).cuda()
        decoded.decompress(new)
        assert torch.equal(decoded._reco_log_steps, steps), form
        assert sum(components(ledger(new, decoded)).values()) == len(new), form
    with torch.no_grad():                                          # a feature MLP that reads the count is refused
        model.reco_mlp_w1[2, 0, 25] = 0.5
        official = cosa_reco_posthoc.CompressedGaussianModel.compress(model)
    new, _ = transcode(CompressedGaussianModel, model.cfg, official, "cuda", forms=(mc.LOGISTIC,))
    with pytest.raises(AssertionError):
        CompressedGaussianModel(model.cfg).cuda().decompress(new)


def test_reco_mlp_head_without_neighbours_roundtrips_in_the_stack():
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab import maskcoder as mc
    from gsclab.models import cosa_reco_posthoc
    from gsclab.models.cosa_stack import CompressedGaussianModel
    from gsclab.models.features_first_mask import transcode

    model = _ffmask_model_with_random_state(n=3000, module="gsclab.models.cosa_stack",
                                            reco_step_streams=["offset", "gaussian_scaling", "feat"],
                                            reco_step_mask_free=["feat"], reco_step_head="mlp", reco_step_hidden=8)
    model.eval()
    g = torch.Generator("cuda").manual_seed(11)
    with torch.no_grad():
        model.log_offset_coding_scale.fill_(3.0)
        context, lps, active = model.encoder_head_inputs()
        f = torch.cat([context.float(), lps.float(), active.float()[:, None]], 1)
        assert model.reco_mlp_inputs == 26 and model.reco_mask_columns() == [25]
        w1 = torch.randn(3, 8, 26, device="cuda", generator=g) * 0.3
        w1[2][:, 25] = 0.0
        model.set_reco_head(f.mean(0), f.std(0), w1, torch.randn(3, 8, device="cuda", generator=g) * 0.3,
                            torch.randn(3, 8, device="cuda", generator=g) * 0.5, torch.zeros(3), -0.02)
        assert sum(p.numel() for p in model.reco_head_parameters()) == 52 + 3 * (8 * 26 + 8 + 8 + 1) + 1
        official = cosa_reco_posthoc.CompressedGaussianModel.compress(model)
        steps = model._reco_log_steps.clone()
    assert steps.std(0).min() > 0.05
    for form in (mc.TABLE, mc.LOGISTIC):
        new, _ = transcode(CompressedGaussianModel, model.cfg, official, "cuda", forms=(form,))
        decoded = CompressedGaussianModel(model.cfg).cuda()
        decoded.decompress(new)
        assert torch.equal(decoded._reco_log_steps, steps), form


def test_stack_on_gm_roundtrips_with_snapped_anchors_and_its_geometric_context():
    """gsclab.models.cosa_stack_geo (E066): the stack on GM (a scene's own geometric encoder here, no shared block),
    with E059's snapped anchors (L = 1) and the P3(8) head: the decoder rebuilds the encoder's geometric description
    of the snapped anchors and derives the encoder's factors; the mask and anchors are the encoder's, the attributes
    within half of their per-anchor step, and the ledger sums to the size, in every mask form."""
    import torch
    from gsclab.bitstream import components, ensure_cosa_importable, ledger

    ensure_cosa_importable()
    from gsclab import maskcoder as mc
    from gsclab.models import cosa_stack_geo
    from gsclab.models.context_octree import snap
    from gsclab.models.features_first_mask import transcode

    model = _ffmask_model_with_random_state(n=3000, module="gsclab.models.cosa_stack_geo", geo_width=8,
                                            reco_step_streams=["offset", "gaussian_scaling", "feat"],
                                            reco_step_mask_free=["feat"], reco_step_head="mlp", reco_step_hidden=8)
    model.eval()
    g = torch.Generator("cuda").manual_seed(13)
    with torch.no_grad():
        model.geo_project.weight.normal_(0, 0.5, generator=g)        # GM's context moves the priors (it starts at 0)
        model.geo_project.bias.normal_(0, 0.1, generator=g)
        model.log_offset_coding_scale.fill_(3.0)
        model.log_gaussian_scaling_coding_scale.fill_(3.0)
        moved = snap(model, 1)
        assert moved["moved_fraction"] > 0.3 and model.anchor_coords.dtype == torch.float64
        context, lps, active = model.encoder_head_inputs()
        f = torch.cat([context.float(), lps.float(), active.float()[:, None]], 1)
        w1 = torch.randn(3, 8, 26, device="cuda", generator=g) * 0.3
        w1[2][:, 25] = 0.0
        model.set_reco_head(f.mean(0), f.std(0), w1, torch.randn(3, 8, device="cuda", generator=g) * 0.3,
                            torch.randn(3, 8, device="cuda", generator=g) * 0.5, torch.zeros(3), -0.02)
        official = cosa_stack_geo.RecoGeo.compress(model)            # COSA's order, GM's compress, with steps
        steps = model._reco_log_steps.clone()
        description = model.geo_description.clone()
    assert steps.std(0).min() > 0.05
    for form in (mc.TABLE, mc.LOGISTIC):
        new, _ = transcode(cosa_stack_geo.CompressedGaussianModel, model.cfg, official, "cuda", forms=(form,))
        decoded = cosa_stack_geo.CompressedGaussianModel(model.cfg).cuda()
        decoded.decompress(new)
        assert torch.equal(decoded.geo_description.cpu(), description.cpu()), form
        assert torch.equal(decoded._reco_log_steps, steps), form
        assert torch.equal(decoded.hard_offset_mask, model.hard_offset_mask), form
        assert torch.equal(decoded.anchor, model.anchor), form
        gain = steps.exp()
        s_gs = model.log_gaussian_scaling_coding_scale.exp() + 1e-8
        assert ((decoded.log_gaussian_scaling - model.log_gaussian_scaling).abs()
                <= 0.5 / (s_gs * gain[:, 1, None]) + 1e-4).all(), form
        assert sum(components(ledger(new, decoded)).values()) == len(new), form


def test_anchor_pruning_leaves_out_anchors_and_the_container_decodes_the_kept_ones():
    """gsclab.probes.anchor_pruning.keep_anchors (E067): every per-anchor tensor loses the left-out anchors; O3's
    container of the kept anchors decodes to exactly those anchors and their mask, and is smaller."""
    import torch
    from gsclab.bitstream import ensure_cosa_importable

    ensure_cosa_importable()
    from gsclab.models import cosa_orbit
    from gsclab.probes.anchor_pruning import PER_ANCHOR, keep_anchors

    model = _ffmask_model_with_random_state(n=600, module="gsclab.models.cosa_orbit")
    model.eval()
    with torch.no_grad():
        full = model.compress()
    keep = (torch.rand(600, generator=torch.Generator().manual_seed(3)) > 0.1).cuda()
    expected = {name: getattr(model, name).detach()[keep].clone() for name in (*PER_ANCHOR, "anchor")}
    keep_anchors(model, keep)
    for name, value in expected.items():
        assert torch.equal(getattr(model, name).detach(), value), name
    assert model.anchor_coords.shape[0] == int(keep.sum()) == model.hard_offset_mask.shape[0]
    with torch.no_grad():
        data = model.compress()
    decoded = cosa_orbit.CompressedGaussianModel(model.cfg).cuda()
    decoded.decompress(data)
    assert torch.equal(decoded.anchor, model.anchor)
    assert torch.equal(decoded.hard_offset_mask.bool(), model.hard_offset_mask.bool())
    assert len(data) < len(full)


def test_anchor_pruning_spread_skips_neighbours_and_clustered_counts_them():
    """gsclab.probes.anchor_pruning.spread and clustered (E067's diagnosis): spread takes the order's anchors, skipping
    any within the radius (Chebyshev, voxels) of one already taken; clustered is the share of a group's anchors with
    another member within the radius."""
    import torch
    from gsclab.probes.anchor_pruning import clustered, spread

    coords = torch.tensor([[0, 0, 0], [1, 0, 0], [5, 5, 5], [7, 5, 5], [20, 0, 0]])
    order = torch.arange(5)
    assert spread(order, coords, 3, 1).tolist() == [0, 2, 3]
    assert spread(order, coords, 3, 2).tolist() == [0, 2, 4]
    assert clustered(coords, torch.tensor([0, 1, 4]), 1) == 2 / 3
    assert clustered(coords, torch.tensor([2, 3]), 1) == 0.0
    assert clustered(coords, torch.tensor([2, 3]), 2) == 1.0


def test_fcgs_dictionary_applies_the_notes_rule(tmp_path):
    """E069's block: savings of FD per scene (mean over lambda and seed, paired by lambda and seed; F0 pairs with
    every seed), the rule 1-4 (mean > 2 SE, drop-one min > 0, every lambda > 0, >= 0.5 %), H69-D needs FM and FDr,
    the budget check flags 80k >= 0.2 % lower."""
    import json as _json

    from gsclab.analysis import fcgs_dictionary as fd

    def write(path, payload):
        path.mkdir(parents=True, exist_ok=True)
        (path / "results.json").write_text(_json.dumps({"fcgs": payload}))

    scenes = [f"s{i}" for i in range(5)]
    factor = {"F0": 1.00, "FR": 0.99, "FM": 0.985, "FDr": 0.986, "FD": 0.975}    # FD ~1 % under FM and FDr
    for lam in fd.LAMBDAS:
        def test_set(arm, seed):
            return {sc: {s: {"ideal": 1e6 * (1 + i) * factor[arm] * (1 + 0.001 * (seed or 0)) * (1 + 0.0005 * i),
                             "coded": 1.01e6 * (1 + i) * factor[arm]} for s in fd.STREAMS}
                    for i, sc in enumerate(scenes)}
        write(tmp_path / "test" / f"lmb{lam}" / "F0", {"test": test_set("F0", None)})
        for arm in fd.ARMS:
            for seed in fd.SEEDS:
                write(tmp_path / "test" / f"lmb{lam}" / f"{arm}_seed{seed}", {"test": test_set(arm, seed)})
    runs = fd.test_runs(tmp_path)
    assert len(runs) == 27
    h = fd.hypotheses(runs)
    assert h["complete"] and h["H69-D"] and h["H69-E"]
    assert h["FM"]["rule"]["mean"] == pytest.approx(100 * (0.985 - 0.975) / 0.985, rel=1e-3)
    assert h["FM"]["savings"]["pairs"] == 6 and set(h["FM"]["savings"]["per_lambda"]) == set(fd.LAMBDAS)
    sv = fd.savings(runs, "F0", "FD")
    assert sv["pairs"] == 6                   # FD seed 1 carries x1.001: (2.5 + 100 * (1 - 0.975 * 1.001)) / 2
    assert sum(sv["scenes"].values()) / 5 == pytest.approx((2.5 + 100 * (1 - 0.975 * 1.001)) / 2, rel=1e-6)
    # a saving below 0.5 % with 1-3 met is "small"
    small = fd.rule({"scenes": {f"s{i}": 0.2 + 0.01 * i for i in range(5)}, "per_lambda": {lam: 0.2 for lam in fd.LAMBDAS}})
    assert small["c1"] and small["c2"] and small["c3"] and not small["c4"] and small["small"] and not small["met"]
    # budget: 80k lower by 0.3 % -> short
    dev = lambda total: {"dev": {"d0": {s: {"ideal": total / 3} for s in fd.STREAMS}}}    # noqa: E731
    write(tmp_path / "lmb0.0004" / "FD_seed0", dev(1000.0))
    write(tmp_path / "lmb0.0004" / "FD_seed0_80k", dev(997.0))
    write(tmp_path / "lmb0.0004" / "FM_seed0", dev(1000.0))
    write(tmp_path / "lmb0.0004" / "FM_seed0_80k", dev(999.0))
    b = fd.budget(tmp_path)
    assert b["FD"]["short"] and not b["FM"]["short"] and b["FD"]["lower_pct"] == pytest.approx(0.3)
    assert "H69-D" in fd.block(tmp_path)


def test_fcgs_dictionary_desc_reads_entries_curves_and_seeds(tmp_path):
    """E069's descriptive items: the entries' means over the first and last 1,000 steps (FD, FDr), the dev curve's
    saving against FR at the same step and each arm's own fall over its last 20,000 steps, the seeds' per-scene
    spread on the test scenes and FD's per-scene saving against FM and FDr at the same seed; unfinished runs are not
    read."""
    import json as _json

    from gsclab.analysis import fcgs_dictionary as fd
    from gsclab.analysis import fcgs_dictionary_desc as dd

    lam = "0.0004"
    factor = {"FR": 1.0, "FM": 0.985, "FD": 0.99, "FDr": 0.99}
    for arm in fd.ARMS:
        for seed in fd.SEEDS:
            d = tmp_path / f"lmb{lam}" / f"{arm}_seed{seed}_80k"
            d.mkdir(parents=True)
            rec = []
            for it in range(100, 80001, 100):
                r = {"iteration": it, "bits_per_gaussian": 90.0}
                if arm in dd.ENTRY_ARMS:
                    e = 10.0 if it <= 1000 else (40.0 + seed if it > 79000 else 20.0)
                    r.update({f"entries_{s}": e for s in fd.STREAMS})
                rec.append(r)
                if it % 5000 == 0:
                    rec.append({"iteration": it, "test_dev_bits": (1000.0 - it / 1000) * factor[arm] * (1 + 0.001 * seed)})
            (d / "metrics.jsonl").write_text("\n".join(_json.dumps(r) for r in rec) + "\n")
            (d / "results.json").write_text(_json.dumps({"fcgs": {}}))
    unfinished = tmp_path / "lmb0.0016" / "FD_seed0_80k"            # no results.json: not read
    unfinished.mkdir(parents=True)
    (unfinished / "metrics.jsonl").write_text(_json.dumps({"iteration": 100, "entries_fea": 1.0, "entries_feq": 1.0,
                                                           "entries_geo": 1.0}) + "\n")
    en = dd.entries(tmp_path)
    assert set(en) == {(a, lam, s) for a in dd.ENTRY_ARMS for s in fd.SEEDS}
    assert en[("FD", lam, 1)]["feq"] == pytest.approx((10.0, 41.0))
    rows = {r["arm"]: r for r in dd.curve_rows(dd.curves(tmp_path))}
    assert rows["FD"]["seeds"] == 2 and rows["FD"]["saving"][80000] == pytest.approx(1.0)
    assert rows["FM"]["saving"][5000] == pytest.approx(1.5) and rows["FR"]["saving"] == {}
    assert rows["FR"]["fall"] == pytest.approx(100 * (940 - 920) / 940)
    # the test scenes: FD's seed 1 carries x1.002, FM's none
    scenes = [f"s{i}" for i in range(4)]
    for arm, mult in (("FD", 1.002), ("FM", 1.0)):
        for seed in fd.SEEDS:
            d = tmp_path / "test" / f"lmb{lam}" / f"{arm}_seed{seed}_80k"
            d.mkdir(parents=True)
            test = {sc: {s: {"ideal": 1e6 * (1 + i) * factor[arm] * (mult if seed else 1.0)} for s in fd.STREAMS}
                    for i, sc in enumerate(scenes)}
            (d / "results.json").write_text(_json.dumps({"fcgs": {"test": test}}))
    runs = fd.test_runs(tmp_path, "_80k")
    sd, fm = dd.seeds(runs), dd.forms(runs)
    assert sd[("FD", lam)][0] == pytest.approx(0.2) and sd[("FM", lam)][1] == pytest.approx(0.0)
    assert fm[("FM", lam, 0)][0] == pytest.approx(100 * (0.985 - 0.99) / 0.985) and ("FDr", lam, 0) not in fm
    assert "表の実効の項目の数" in dd.markdown(tmp_path)


def test_fcgs_bridge_keeps_the_decoder_positions_in_place_of_gpcc(tmp_path):
    """The G-PCC stub keeps the positions FCGS's encoder hands to G-PCC (float32, same order) beside the bitstream and
    reports no position bits; the report's part names follow FCGS's compress() return order."""
    import numpy as np
    import torch
    from gsclab import fcgs_bridge as fb

    xyz = torch.tensor([[0.0, 1.5, -2.0], [3.25, 0.0, 1.0]], dtype=torch.float64)
    out = fb._keep_positions(xyz, tmp_path / "xyz_gpcc.bin")
    assert out[-1]["file_size"]["total"] == 0.0
    kept = np.load(tmp_path / "xyz.npy")
    assert kept.dtype == np.float32 and np.array_equal(kept, xyz.numpy().astype(np.float32))
    assert fb.PARTS[:3] == ("total", "xyz", "mask") and len(fb.PARTS) == 12


def test_decoder_learning_chunks_cover_every_anchor_once_in_growing_sizes():
    """Candidate 22's preliminary probe: a fixed random order cut into first, first, 2 first, 4 first, ... (the last
    chunk takes the rest); every anchor exactly once; the same seed gives the same order."""
    import torch
    from gsclab.probes import decoder_learning as dl

    parts = dl.chunks(1000, first=0.01, seed=0)
    assert [len(p) for p in parts] == [10, 10, 20, 40, 80, 160, 320, 360]
    assert torch.equal(torch.cat(parts).sort().values, torch.arange(1000))
    assert all(torch.equal(a, b) for a, b in zip(parts, dl.chunks(1000, first=0.01, seed=0)))


def test_final_eval_job_lists_come_smallest_share_first(monkeypatch):
    """E068's job lists: ascending GPU share, ties in the note's order (a stable sort on the share's column)."""
    from gsclab.analysis import final_eval as fe

    jobs = [("mipnerf360", "bicycle", "O3", "0.002", 0, 16.5, "s", "o"), ("tandt", "train", "O3", "0.001", 0, 6.0, "s", "o"),
            ("tandt", "train", "O0", "0.001", 0, 6.0, "s", "o"), ("mipnerf360", "room", "O3", "0.002", 1, 8.0, "s", "o")]
    monkeypatch.setitem(fe.JOB_GB, "anneal", (lambda: iter(jobs), 5))
    assert [(j[1], j[2]) for j in fe.smallest_first("anneal")] == [("train", "O3"), ("train", "O0"), ("room", "O3"),
                                                                  ("bicycle", "O3")]
    assert fe.JOB_GB["train"][1] == 4 and fe.JOB_GB["stack"][1] == 0


def test_final_eval_maps_every_point_to_its_runs():
    """gsclab.analysis.final_eval (E068): the 120 points (10 scenes x 3 lambdas x 2 seeds x O0, O3) map to distinct
    30,000-iteration runs as the note's table says (playroom's seed 0 from E011 with O0's lambda 0.004 from E001, seed
    1 from E012 with O0's lambda 0.004 from E011; the six E023 scenes' seed 1 new in E068), to distinct A stages named
    by arm, lambda and seed, and the O3 + A runs to containers under outputs/E068/E068/."""
    from gsclab.analysis import final_eval as fe
    from gsclab.paths import OUTPUTS

    db = ("deep_blending", "playroom")
    assert fe.source(*db, "O0", "0.004", 0) == OUTPUTS / "E001/deep_blending/playroom/float_lmb0.004"
    assert fe.source(*db, "O0", "0.004", 1) == OUTPUTS / "E011/deep_blending/playroom/float_lmb0.004_seed1"
    assert fe.source(*db, "O3", "0.001", 0) == OUTPUTS / "E011/deep_blending/playroom/orbit_lmb0.001_rotsteps"
    assert fe.source(*db, "O0", "0.016", 0) == OUTPUTS / "E011/deep_blending/playroom/float_lmb0.016"
    assert fe.source(*db, "O3", "0.001", 1) == OUTPUTS / "E012/deep_blending/playroom/orbit_lmb0.001_rotsteps_seed1"
    assert fe.source("mipnerf360", "bicycle", "O3", "0.002", 0) == OUTPUTS / "E023/mipnerf360/bicycle/orbit_lmb0.002_rotsteps_seed0"
    assert fe.source("mipnerf360", "bicycle", "O3", "0.002", 1) == OUTPUTS / "E068/mipnerf360/bicycle/orbit_lmb0.002_rotsteps_seed1"
    assert fe.source("mipnerf360", "room", "O0", "0.008", 1) == OUTPUTS / "E013/mipnerf360/room/float_lmb0.008_seed1"
    assert fe.annealed(*db, "O3", "0.001", 0) == OUTPUTS / "E068/deep_blending/playroom/orbit_lmb0.001_rotsteps_seed0_anneal"
    assert fe.stack_dir(*db, "0.001", 0) == OUTPUTS / "E068/E068/deep_blending/playroom/orbit_lmb0.001_rotsteps_seed0_anneal"
    points = [(d, s, a, lam, seed) for d, s, lams in fe.scenes() for lam in lams for seed in fe.SEEDS for a in fe.ARMS]
    assert len(points) == 120
    assert len({fe.source(*p) for p in points}) == 120 and len({fe.annealed(*p) for p in points}) == 120
    assert sum(fe.source(*p).parts[-4] == "E068" for p in points) == 36


def test_final_geo_maps_every_point_to_its_runs():
    """gsclab.analysis.final_geo (E071): the 120 points (10 scenes x 3 lambdas x 2 seeds x GD, O3) map to distinct
    30,000-iteration runs (GD all new under outputs/E071, named with gd6 and the seed; O3 as E068's table except the
    six E023 scenes' seed 1, new under outputs/E071) and to distinct A stages under outputs/E071; the train list has
    the 78 new runs and GD's runs carry E047's GD6 block and E047's GD flags."""
    from gsclab.analysis import final_eval as fe
    from gsclab.analysis import final_geo as fg
    from gsclab.paths import OUTPUTS

    assert fg.source("mipnerf360", "bicycle", "GD", "0.002", 1) == \
        OUTPUTS / "E071/mipnerf360/bicycle/orbit_geo_lmb0.002_rotsteps_gd6_seed1"
    assert fg.source("mipnerf360", "bicycle", "O3", "0.002", 1) == OUTPUTS / "E071/mipnerf360/bicycle/orbit_lmb0.002_rotsteps_seed1"
    assert fg.source("mipnerf360", "bicycle", "O3", "0.002", 0) == fe.source("mipnerf360", "bicycle", "O3", "0.002", 0)
    assert fg.source("deep_blending", "playroom", "O3", "0.001", 1) == \
        OUTPUTS / "E012/deep_blending/playroom/orbit_lmb0.001_rotsteps_seed1"
    assert fg.annealed("tandt", "train", "GD", "0.016", 0) == \
        OUTPUTS / "E071/tandt/train/orbit_geo_lmb0.016_rotsteps_gd6_seed0_anneal"
    points = [(d, s, a, lam, seed) for d, s, lams in fg.scenes() for lam in lams for seed in fg.SEEDS for a in fg.ARMS]
    assert len(points) == 120
    assert len({fg.source(*p) for p in points}) == 120 and len({fg.annealed(*p) for p in points}) == 120
    assert all(fg.annealed(*p).parts[-4] == "E071" for p in points)
    assert sum(fg.source(*p).parts[-4] == "E071" for p in points) == 78
    assert f"model.shared_prior={OUTPUTS / 'E047/pretrain/gd6/shared_prior.pt'}" in fg.GD_OVERRIDES
    assert {"model.geo_width=32", "model.geo_scales=5", "model.geo_dict_entries=128", "model.geo_dict_dim=32",
            "model.geo_dict_hidden=64", "model.orbit_rotation=true", "model.orbit_channel_steps=true"} <= set(fg.GD_OVERRIDES)
    assert all(fg.GD_GB[s] == fg.O3_GB[s] + 1.0 for s in fg.O3_GB) and len(fg.O3_GB) == 10


def test_final_geo_scene_level_rule_and_job_order(monkeypatch):
    """E071's N: the mean of the scene means > 2 SE of the 10 scene means, > 0 without any one scene, and the 60
    points' mean > 0 without any one point; the job lists come smallest share first (stable)."""
    from gsclab.analysis import final_geo as fg

    def diffs(per_scene):
        return [("d", f"s{i}", j, seed, v) for i, vals in enumerate(per_scene) for j, seed, v in vals]

    even = [[(j, seed, 0.03 + 0.002 * i) for j in range(3) for seed in (0, 1)] for i in range(10)]
    s = fg.scene_level(diffs(even))
    assert len(s["scenes"]) == 10 and abs(s["mean"] - 0.039) < 1e-9 and fg.n_holds(s)
    one_scene = [[(j, seed, 0.0) for j in range(3) for seed in (0, 1)] for _ in range(9)] + \
                [[(j, seed, 0.5) for j in range(3) for seed in (0, 1)]]
    s = fg.scene_level(diffs(one_scene))
    assert s["mean"] > 0 and s["drop_scene_min"] == 0.0 and not fg.n_holds(s)
    one_point = [[(j, seed, 0.001) for j in range(3) for seed in (0, 1)] for _ in range(10)]
    one_point[3][0] = (0, 0, 2.0)
    s = fg.scene_level(diffs(one_point))
    assert s["drop_point_min"] > 0 and s["drop_scene_min"] > 0 and not fg.n_holds(s)      # 2 SE fails
    jobs = [("mipnerf360", "bicycle", "GD", "0.002", 0, 16.5, "o"), ("tandt", "train", "O3", "0.001", 1, 5.0, "o"),
            ("tandt", "train", "GD", "0.001", 0, 6.0, "o"), ("mipnerf360", "room", "GD", "0.002", 1, 8.0, "o")]
    monkeypatch.setitem(fg.JOB_GB, "train", (lambda: iter(jobs), 5))
    assert [(j[1], j[2]) for j in fg.smallest_first("train")] == [("train", "O3"), ("train", "GD"), ("room", "GD"),
                                                                 ("bicycle", "GD")]
    assert [(j[1], j[2]) for j in fg.smallest_first("train", 8.0)] == [("train", "O3"), ("train", "GD"), ("room", "GD")]


def test_fcgs_headroom_geometry_features_and_channel_groups_are_causal():
    """gsclab.probes.fcgs_headroom: 24 standardised position features per Gaussian (finite); with channel groups
    (CC3, CC8) the prediction of a group does not change when that group's or a later group's symbols change (only
    the decoded earlier groups are read), and without groups the symbols are not read at all."""
    import torch
    from gsclab.probes import fcgs_headroom as fh

    torch.manual_seed(0)
    xyz = torch.randn(300, 3) * torch.tensor([3.0, 1.0, 0.2])
    g = fh.geometry(xyz, threads=1)
    assert g.shape == (300, 24) and torch.isfinite(g).all()
    assert g.mean(0).abs().max() < 1e-4
    n = 7
    r = {"ctx": torch.randn(n, 5), "hyper": torch.randn(n, 2), "x": torch.randn(n, 8), "g": torch.randn(n, 24)}
    for arm in ("noG", "G", "CC3", "CC8"):
        extra = fh.Extra(arm, 7 + (24 if arm == "G" else 0), 8, gate=0.0)
        for j, cols in enumerate(fh.GROUPS[arm] or [list(range(8))]):
            later = [c for grp in (fh.GROUPS[arm] or [list(range(8))])[j:] for c in grp]
            changed = dict(r, x=r["x"].clone())
            changed["x"][:, later] += 10.0
            a, b = extra(r), extra(changed)
            for t, u in zip(a, b):
                assert torch.allclose(t[:, cols], u[:, cols]), (arm, j)


def test_transfer_aligned_settings_pair_the_families_and_stage_seeds(tmp_path, monkeypatch):
    """E070's probe: S2 moves between the two Scaffold-GS stage seeds of one scene within a family (O0: E023 and E070;
    SBF: E042 and E070), S3 from the other two scenes' four runs of the same family, S1S between SBF's codec seeds
    (only once those runs exist); a target is listed only when it and its sources are complete."""
    from gsclab.probes import transfer_aligned as ta

    monkeypatch.setattr(ta, "OUTPUTS", tmp_path)

    def finish(path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "results.json").write_text("{}")

    for family in ("U", "S"):
        for scene in ta.SCENES:
            for sg in (0, 1):
                finish(ta.run_path(family, scene, sg))
    assert ta.run_path("U", "counter", 0) == tmp_path / "E023/mipnerf360/counter/float_lmb0.002_seed0"
    assert ta.run_path("S", "counter", 0) == tmp_path / "E042/mipnerf360/counter/shared_film_lmb0.002_s128f_seed0"
    assert ta.run_path("S", "kitchen", 1) == tmp_path / "E070/mipnerf360/kitchen/shared_film_lmb0.002_s128f_sg1_seed0"
    jobs = ta.settings(["S2U", "S2S", "S3U", "S3S", "S1S"])
    by = lambda name: [(t, s) for n, t, s in jobs if n == name]
    assert len(by("S2U")) == len(by("S2S")) == len(by("S3U")) == len(by("S3S")) == 6 and not by("S1S")
    for target, sources in by("S2S"):
        assert sources == [ta.run_path("S", target.parent.name, 1 - ("_sg1_" in target.name))]
    for target, sources in by("S3U"):
        assert len(sources) == 4 and all(s.parent.name != target.parent.name and s.name.startswith("float") for s in sources)
    for scene in ta.SCENES:
        finish(ta.run_path("S", scene, 0, 1))
    s1 = [(t.name, [s.name for s in src]) for n, t, src in ta.settings(["S1S"])]
    assert len(s1) == 6 and ("shared_film_lmb0.002_s128f_seed1", ["shared_film_lmb0.002_s128f_seed0"]) in s1


def test_transfer_aligned_readings_follow_the_note_s_rules(tmp_path):
    """E070's block: rho over each setting's 6 targets (calibrated MS, ratio of means); G70 = S2S small, C70 = S2U
    large, H70 = S3S small; no reading before the four settings are complete; S1S read only when present."""
    from gsclab.analysis import transfer_aligned as ta

    def write(run, moved):
        heads = {"ms": 1.5, "me": 1.7, "mc": 1.4, "gs": 8.0, "gs_b0": 8.1, "ps": 3.5, "ps_b0": 3.52, "fe": 50.0,
                 "fe_b0": 50.05}
        report = {"run": run, "ledger_mask": 2.0, "self": heads}
        for s, v in moved.items():
            cal = {"ms": v, "me": v + 0.2, "gs": 8.0, "ps": 3.5, "fe": 50.0}
            report[s] = {"sources": [], **{k: x for h in cal for k, x in ((h, cal[h] + 0.1), (h + "_calibrated", cal[h]))}}
            if s.startswith("S3"):
                report[s].update({f"ms_{b}": v + 0.1 for b in ("residual", "dict", "dict_frozen")})
                report[s].update({f"ms_{b}_calibrated": v for b in ("residual", "dict", "dict_frozen")})
        (tmp_path / (run.replace("/", "__") + ".json")).write_text(json.dumps(report))

    runs = {"U": ["E023/mipnerf360/{}/float_lmb0.002_seed0", "E070/mipnerf360/{}/float_lmb0.002_sg1_seed0"],
            "S": ["E042/mipnerf360/{}/shared_film_lmb0.002_s128f_seed0",
                  "E070/mipnerf360/{}/shared_film_lmb0.002_s128f_sg1_seed0"]}
    moved = {"U": {"S2U": 2.5, "S3U": 2.6}, "S": {"S2S": 1.6, "S3S": 1.8}}   # SELF saving 0.5: rho -1, -1.2, 0.8, 0.4
    for family, patterns in runs.items():
        for scene in ta.SCENES:
            for i, pattern in enumerate(patterns):
                write(pattern.format(scene), moved[family] if (family, i) != ("S", 1) or scene != "bonsai" else
                      {"S2S": 1.6})
    rs = ta.reports(tmp_path)
    assert [r["family"] for r in rs] == ["S"] * 6 + ["U"] * 6 and rs[1]["stage_seed"] == 1
    assert ta.readings(rs) == {}                               # S3S has 5 of its 6 targets
    assert "揃ってから読む" in ta.block(rs)
    write(runs["S"][1].format("bonsai"), {"S2S": 1.6, "S3S": 1.8})
    rs = ta.reports(tmp_path)
    out = ta.readings(rs)
    assert out["rho"]["S2S"] == pytest.approx(0.8) and out["rho"]["S2U"] == pytest.approx(-1.0)
    assert out["G70"] and out["C70"] and not out["H70"] and "S1S" not in out
    text = ta.block(rs)
    assert "G70（S2Sが小さい：共有のセットで座標がそろう）：成り立つ" in text and "学ぶシーンを増やす形" in text
    assert "R3（記述）：S3のMSの形" in text and ta.summary(rs, "S3S", "ms", form="ms_dict")["rho"] == pytest.approx(0.4)


def test_transfer_pool_settings_draw_the_pools(tmp_path, monkeypatch):
    """E073's probe: S4S draws 40,000 anchors from each of the twelve DL3DV sources (E055's S4); S4Sin / S4Sout split
    them by whether E035 learnt S128 on the scene; the curve keeps 160,000 rows in all (three fixed draws of 4 and of 8
    scenes, and all twelve). Targets are E070's six S runs, listed only with their E070 report and every source; the
    trial puts its one run in every setting's place; a source's first rows are its draw."""
    import torch

    from gsclab import dl3dv
    from gsclab.analysis import transfer_pool as analysis
    from gsclab.probes import transfer_aligned as ta
    from gsclab.probes import transfer_pool as tp

    monkeypatch.setattr(tp, "OUTPUTS", tmp_path)
    monkeypatch.setattr(ta, "OUTPUTS", tmp_path)

    def finish(path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "results.json").write_text("{}")

    e035 = {s[:16] for s in dl3dv.E035_SCENES}
    assert tp.SETTINGS == analysis.SETTINGS and tp.INSIDE == analysis.INSIDE
    assert set(tp.INSIDE) == {s[:16] for s in dl3dv.E035_SCENES[:6]} and not set(tp.OUTSIDE) & e035
    pools = tp.pools()
    assert pools["S4S"] == (tp.DL3DV_SCENES, 40000) and len(set(tp.DL3DV_SCENES)) == 12
    assert pools["S4Sin"] == (tp.INSIDE, 40000) and pools["S4Sout"] == (tp.OUTSIDE, 40000)
    for name, (scenes, rows) in pools.items():
        if name.startswith("N"):
            assert len(set(scenes)) == int(name[1:].rstrip("abc")) and 159990 < rows * len(scenes) <= 160000
    assert tp.curve() == tp.curve() and len({pools[f"N4{c}"][0] for c in "abc"}) == 3
    assert len({pools[f"N8{c}"][0] for c in "abc"}) == 3 and pools["N12"][0] == tp.DL3DV_SCENES
    for target in tp.targets():
        finish(target)
    for scene in tp.DL3DV_SCENES:
        finish(tp.source_run(scene))
    assert not tp.settings(["S4S"])                                    # no E070 reports yet
    for target in tp.targets():
        path = ta.report_path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"run": str(target.relative_to(tmp_path)), "ledger_mask": 3.9, "self": {"ms": 3.4}}))
    jobs = tp.settings(list(tp.SETTINGS))
    assert len(jobs) == 6 * len(tp.SETTINGS)
    s4s = [(t, s, n) for name, t, s, n in jobs if name == "S4S"]
    assert len(s4s) == 6 and all(len(s) == 12 and n == 40000 for _, s, n in s4s)
    assert sorted(t.relative_to(tmp_path).as_posix() for t, _, _ in s4s) == sorted(
        [f"E042/mipnerf360/{s}/shared_film_lmb0.002_s128f_seed0" for s in ta.SCENES]
        + [f"E070/mipnerf360/{s}/shared_film_lmb0.002_s128f_sg1_seed0" for s in ta.SCENES])
    report = tp.new_report(s4s[0][0])
    assert report["self"] == {"ms": 3.4} and report["ledger_mask"] == 3.9 and report["self_from"] == "E070"
    (tp.source_run(tp.INSIDE[0]) / "results.json").unlink()
    assert not tp.settings(["S4S", "S4Sin"]) and len(tp.settings(["S4Sout"])) == 6
    trial = tmp_path / "E073" / "_trial" / "codec"
    finish(trial)
    trial_jobs = tp.settings(["S4S", "N4a"], trial)
    assert len(trial_jobs) == 12 and all(s == [trial] for _, _, s, _ in trial_jobs)
    rep = {key: torch.arange(10).float()[:, None].repeat(1, 2) for key in ("m", "ms", "me", "mc", "gs", "ps", "fe")}
    rep["streams"] = {"feat": {"target": torch.arange(10)}}
    first = tp.first_rows(rep, 3)
    assert first["ms"][:, 0].tolist() == [0, 1, 2] and first["streams"]["feat"]["target"].tolist() == [0, 1, 2]


def test_transfer_pool_readings_follow_the_note_s_rules(tmp_path):
    """E073's block: rho over the six targets (calibrated MS, ratio of means, SELF and the ledger from E070); H73 =
    rho(S4S) >= 1/2; when it fails, the 36-scene pool only if delta = rho(N12) - mean rho(N4a-c) >= 0.2, delta exceeds
    the N4 draws' range and rho(S4S) + delta >= 1/2; nothing is read before every setting has its six targets."""
    from gsclab.analysis import transfer_pool as tp

    patterns = ["E042/mipnerf360/{}/shared_film_lmb0.002_s128f_seed0", "E070/mipnerf360/{}/shared_film_lmb0.002_s128f_sg1_seed0"]
    own = {"ms": 3.4, "me": 3.6, "mc": 3.3, "gs": 7.0, "gs_b0": 7.1, "ps": 3.0, "ps_b0": 3.01, "fe": 41.5, "fe_b0": 41.51}

    def write(values, skip=""):
        for path in tmp_path.glob("*.json"):
            path.unlink()
        for scene in ("counter", "kitchen", "bonsai"):
            for pattern in patterns:
                run = pattern.format(scene)
                report = {"run": run, "ledger_mask": 3.9, "self": own, "self_from": "E070"}
                for setting, v in values.items():
                    if f"{setting} {run}" == skip:
                        continue
                    report[setting] = {"sources": ["E073/dl3dv/074b65972001df85/shared_film_lmb0.002_s128f_seed0"],
                                       "rows_per_source": 40000, "ms": v + 0.1, "ms_calibrated": v}
                    if setting == "S4S":
                        for block in ("residual", "dict", "dict_frozen"):
                            report[setting].update({f"ms_{block}": v + 0.1, f"ms_{block}_calibrated": v + 0.05})
                        for head in ("me", "gs", "ps", "fe"):
                            report[setting].update({head: own[head] + 0.06, head + "_calibrated": own[head] + 0.05})
                (tmp_path / (run.replace("/", "__") + ".json")).write_text(json.dumps(report))
        return tp.reports(tmp_path)

    # SELF saves 0.5 of the file (3.9 -> 3.4): rho = (3.9 - v) / 0.5
    values = {"S4S": 3.75, "S4Sin": 3.7, "S4Sout": 3.8, "N4a": 3.85, "N4b": 3.8, "N4c": 3.8,
              "N8a": 3.75, "N8b": 3.78, "N8c": 3.76, "N12": 3.7}
    rs = write(values, skip="N12 E070/mipnerf360/bonsai/shared_film_lmb0.002_s128f_sg1_seed0")
    assert [r["scene"] for r in rs] == ["counter", "counter", "kitchen", "kitchen", "bonsai", "bonsai"]
    assert tp.readings(rs) == {} and "すべての設定が揃ってから読む" in tp.block(rs, [])
    rs = write(values)                     # rho: S4S 0.3; N4 0.1, 0.2, 0.2 (mean 0.167, range 0.1); N12 0.4
    out = tp.readings(rs)
    assert out["rho"]["S4S"] == pytest.approx(0.3) and not out["H73"] and not out["near"]
    assert out["delta"] == pytest.approx(0.4 - 0.5 / 3) and out["spread4"] == pytest.approx(0.1) and out["more_scenes"]
    text = tp.block(rs, [])
    assert "H73（学ぶシーンを増やすと、そろった空間で別のシーンへ移る）：成り立たない" in text and "36シーン" in text
    assert "R3（記述）：S4SのMSの形" in text and tp.summary(rs, "S4S", "ms", form="ms_dict")["rho"] == pytest.approx(0.2)
    assert tp.summary(rs, "S4S", "gs")["rho"] == pytest.approx(0.5)      # (7.1 - 7.05) / (7.1 - 7.0)
    out = tp.readings(write({**values, "N12": 3.75}))                  # delta 0.133 < 0.2: the line closes
    assert not out["H73"] and not out["more_scenes"]
    assert "この形で閉じる" in tp.block(write({**values, "N12": 3.75}), [])
    out = tp.readings(write({**values, "N4a": 3.9, "N4b": 3.75}))      # N4 0, 0.3, 0.2: range 0.3 > delta 0.233
    assert not out["more_scenes"]
    out = tp.readings(write({**values, "S4S": 3.65}))                  # rho 0.5: H73 holds, near the boundary
    assert out["H73"] and out["near"] and not out["more_scenes"]
    assert "段階C" in tp.block(write({**values, "S4S": 3.65}), [])


def test_fcgs_geo_extra_is_e069s_block_and_reads_only_decoded_groups():
    """E074's geo block (gsclab.fcgs_geo.GeoExtra): with groups "none" and no geometry it is E069's geo block (the same
    parameters for a seed and the same outputs, every form); with cc3 / cc8 a group's prediction does not move when
    that group's or a later group's symbols change, and does move with an earlier group's; the geometry features
    enter only when asked; the input widths."""
    import torch

    from gsclab import fcgs_dict as fd
    from gsclab import fcgs_geo as fg

    n, sizes = 9, {"width": 32, "entries": 8, "heads": 4}
    torch.manual_seed(0)
    r = {"ctx": torch.randn(n, 123), "hyper": torch.randn(n, 16), "x": torch.randn(n, 8), "g": torch.randn(n, 24)}
    for form in ("mlp", "dict", "dict_frozen"):
        ours, theirs = fg.GeoExtra(form, seed=34, **sizes), fd.Extra("geo", form, seed=34, **sizes)
        a, b = ours.state_dict(), theirs.state_dict()
        assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
        assert all(torch.equal(t, u) for t, u in zip(ours(r), theirs(r)))
    for groups in ("cc3", "cc8"):
        for use_g in (False, True):
            extra = fg.GeoExtra("mlp", groups, use_g, seed=1, **sizes)
            for j, cols in enumerate(fg.GROUPS[groups]):
                later = [c for grp in fg.GROUPS[groups][j:] for c in grp]
                changed = dict(r, x=r["x"].clone())
                changed["x"][:, later] += 10.0
                assert all(torch.allclose(t[:, cols], u[:, cols]) for t, u in zip(extra(r), extra(changed))), (groups, j)
            changed = dict(r, x=r["x"].clone())
            changed["x"][:, fg.GROUPS[groups][0]] += 10.0
            second = fg.GROUPS[groups][1]
            assert not torch.allclose(extra(r)[0][:, second], extra(changed)[0][:, second])
            assert torch.equal(extra(r)[0], extra(dict(r, g=r["g"] + 1.0))[0]) != use_g
    width = lambda gr, ug: fg.GeoExtra("mlp", gr, ug, **sizes).inp.in_features          # noqa: E731
    assert width("none", False) == 123 + 16 + 1 and width("cc3", True) == 123 + 16 + 8 + 3 + 24
    assert width("cc8", False) == 123 + 16 + 8 + 8 and width("none", True) == 123 + 16 + 1 + 24


def test_fcgs_geo_positions_and_features_are_the_decoders():
    """E074's positions: the 16-bit grid coordinates and the devoxelised positions in prepare's row order (Morton
    sort, then the permutation of torch seed 1 from a private generator, which is the global generator's); the 24
    features are finite and standardised, the same again (the decoder's computation, any thread count), and two
    Gaussians in one grid cell break nothing."""
    import numpy as np
    import torch

    from gsclab import fcgs_geo as fg
    from gsclab.fcgs_bridge import fcgs

    fcgs()
    from model.gpcc_utils import devoxelize, sorted_voxels, voxelize

    torch.manual_seed(0)
    xyz = torch.randn(500, 3) * torch.tensor([3.0, 1.0, 0.2])
    xyz[1] = xyz[0]
    grid, pos, lo, hi = fg.voxels(xyz)
    ref, rlo, rhi = voxelize(means=xyz.numpy().astype(np.float32))
    ref = sorted_voxels(voxelized_means=ref)
    torch.manual_seed(1)
    order = torch.randperm(500).numpy()
    assert grid.dtype == np.int64 and np.array_equal(grid, ref[order].astype(np.int64))
    assert grid.min() >= 0 and grid.max() <= 2 ** 16 - 1
    assert np.array_equal(pos, devoxelize(voxelized_means=ref, means_min=rlo, means_max=rhi)[order])
    g = fg.geometry(grid, pos, lo, hi, threads=1)
    assert g.shape == (500, 24) and torch.isfinite(g).all() and g.mean(0).abs().max() < 1e-4
    assert torch.equal(g, fg.geometry(grid.copy(), pos.copy(), lo, hi, threads=2))


def test_fcgs_geo_context_applies_the_note_s_rule(tmp_path):
    """E074 phase 1: reductions against G0 on the dev scenes (total and scene-wise mean, SE over scenes); V* is the
    context arm with the largest total reduction; phase 2 when it is >= 0.5 % and its scene-wise mean > 2 SE; else a
    4x longer pair when the curve's gap grew from 40,000 to 80,000 steps; else stop; nothing before the six arms."""
    from gsclab.analysis import fcgs_geo_context as gc

    scenes = [f"s{i}" for i in range(20)]

    def write(arm, factor, jitter=0.0, curve=(1.0, 1.0)):
        out = tmp_path / f"{arm}_seed0"
        out.mkdir(exist_ok=True)
        dev = {s: {"geo": {"ideal": 1000.0 * (1 + i / 10) * (factor + (jitter if i % 2 else -jitter)), "rows": 10},
                   "gaussians": 10} for i, s in enumerate(scenes)}
        (out / "results.json").write_text(json.dumps({"fcgs_geo": {"dev": dev}}))
        (out / "metrics.jsonl").write_text("\n".join(json.dumps({"iteration": st, "test_dev_geo_bits": 1e6 * c})
                                                     for st, c in zip((40000, 80000), curve)) + "\n")

    for arm in ("G0", "G1", "G1e", "G2", "G3"):
        write(arm, 1.0)
    assert gc.readings(gc.runs(tmp_path)) == {}
    write("G1", 0.990)                                         # 1 % fewer in every scene
    write("G3e", 0.995, jitter=0.03, curve=(0.999, 0.990))     # 0.42 % fewer in total, scene-wise noisy
    out = gc.readings(gc.runs(tmp_path))
    assert out["best"] == "G1" and out["phase2"] and out["reductions"]["G1"]["total"] > 0.99
    write("G1", 1.0)
    out = gc.readings(gc.runs(tmp_path))
    assert out["best"] == "G3e" and not out["phase2"] and out["reductions"]["G3e"]["mean"] < 2 * out["reductions"]["G3e"]["se"]
    assert out["longer_pair"] and out["gaps"][80000] > out["gaps"][40000]
    write("G3e", 0.995, jitter=0.03, curve=(0.990, 0.995))
    out = gc.readings(gc.runs(tmp_path))
    assert not out["phase2"] and not out["longer_pair"]
    text = gc.block(gc.runs(tmp_path), {"F0": None, "FM": None})
    assert "第2段には進まない" in text and "V* = G3e" in text


def test_dl3dv_gs_heldout_draws_outside_every_used_scene():
    """The FCGS line's held-out set: the pool is FCGS's training list minus E069's 500 (sorted by scene id), the draw
    of 100 is fixed by its seed, unique, from the pool, and touches neither E069's scenes nor the official test list."""
    from gsclab import dl3dv_gs, dl3dv_gs_heldout as dh

    candidates = dh.pool()
    used = {r["scene_id"] for r in json.loads(dh.E069_MANIFEST.read_text())["train"]}
    test = {scene for _, scene in dl3dv_gs.official("test")}
    assert len(candidates) == len(dl3dv_gs.official("train")) - len(used) and candidates == sorted(candidates)
    picked = dh.draw(candidates)
    assert picked == dh.draw(candidates) and len({p["scene_id"] for p in picked}) == dh.COUNT
    ids = {p["scene_id"] for p in picked}
    assert ids <= {c[0] for c in candidates} and not ids & used and not ids & test


def test_dl3dv_gs_heldout_later_draws_follow_their_notes(tmp_path, monkeypatch):
    """heldout100b/c/d (E077's, E080's, E084's phase 2): each pool is the training list minus E069's 500 and every earlier
    set, of the size its note writes (6,239, 6,139, 6,039), sorted; each draw is 100 unique scenes by its seed, disjoint
    from E069's scenes, the official test list, heldout100 and each other; a set taken from its written file equals its
    rule; a set is not drawn before the sets it excludes are written (files go to a temporary folder here)."""
    from gsclab import dl3dv_gs, dl3dv_gs_heldout_more as hm

    used = {r["scene_id"] for r in json.loads(hm.E069_MANIFEST.read_text())["train"]}
    test = {scene for _, scene in dl3dv_gs.official("test")}
    seen = {r["scene_id"] for r in hm.picked("heldout100")}
    for name, (seed, excluded, _, size) in hm.DRAWS.items():
        candidates = hm.pool(name)
        assert len(candidates) == size and candidates == sorted(candidates)
        picked = hm.picked(name)
        assert picked == hm.draw(candidates, hm.COUNT, seed)
        ids = {p["scene_id"] for p in picked}
        assert len(ids) == hm.COUNT and ids <= {c[0] for c in candidates}
        assert not ids & used and not ids & test and not ids & seen
        seen |= ids
    real = hm.path_of
    monkeypatch.setattr(hm, "path_of", lambda n: real(n) if n == "heldout100" else tmp_path / f"{n}.json")
    assert not (tmp_path / "heldout100b.json").exists()
    before = hm.picked("heldout100d")
    with pytest.raises(SystemExit):
        hm.write_draw("heldout100d")                       # b and c are not written yet
    assert hm.write_draw("heldout100b") == 0 and hm.write_draw("heldout100c") == 0
    assert hm.write_draw("heldout100d") == 0 and hm.write_draw("heldout100d") == 1     # drawn once
    assert hm.picked("heldout100d") == before
    assert json.loads((tmp_path / "heldout100d.json").read_text())["pool"] == 6039


def test_fcgs_dict_usage_reads_the_block_as_e069_does():
    """The descriptive probe of E069's dictionary blocks: its forward of the block (with no option) gives the block's
    own outputs for each form and stream; with every entry kept it is unchanged; a knocked-out entry gets no weight
    and the rest of each query's weights still sum to 1; a swapped table changes the outputs."""
    import torch

    from gsclab import fcgs_dict as fd
    from gsclab.probes import fcgs_dict_usage as du

    torch.manual_seed(0)
    sizes = {"width": 32, "entries": 8, "heads": 4}
    for stream in ("fea", "feq", "geo"):
        ctx_dim, hyper_dim, channels = fd.SIZES[stream]
        r = {"ctx": torch.randn(5, ctx_dim), "hyper": torch.randn(5, hyper_dim), "x": torch.randn(5, channels)}
        for form in ("dict", "dict_frozen"):
            extra = fd.Extra(stream, form, seed=3, **sizes).eval()
            with torch.no_grad():
                weights = []
                ours = du.extra_with(extra, r, weights=weights)
                assert all(torch.equal(t, u) for t, u in zip(ours, extra(r))), (stream, form)
                assert len(weights) == len(extra.groups) and weights[0].shape == (4, 5, 8)
                keep = torch.ones(8, dtype=torch.bool)
                assert all(torch.equal(t, u) for t, u in zip(du.extra_with(extra, r, keep=keep), ours))
                keep[[1, 5]] = False
                weights = []
                du.extra_with(extra, r, keep=keep, weights=weights)
                assert all(float(a[..., [1, 5]].abs().max()) == 0.0 for a in weights)
                assert all(torch.allclose(a.sum(-1), torch.ones(4, 5)) for a in weights)
                other = du.extra_with(extra, r, table=torch.randn(8, 32))
                assert not torch.allclose(other[0], ours[0])


def test_fcgs_dict_usage_block_keeps_e069_s_results(tmp_path):
    """The usage description goes between its own markers after E069's results block, which it leaves as it was;
    writing it twice gives one block; FDr rows have no table swap."""
    from gsclab.analysis import fcgs_dict_usage as du

    note = tmp_path / "E069.md"
    note.write_text("# E069\n\n<!-- results:start -->\nthe results\n<!-- results:end -->\n")
    stream = {"extra_share_pct": 3.2, "per_query_entries": 11.5, "mean_dist_entries": 70.0, "entries_top_1pct": 30,
              "top8_share": 0.4, "knock_top_pct": 0.8, "knock_random_pct": 0.05}
    rs = [{"lam": 0.0004, "arm": arm, "seed": 0, "streams": {s: dict(stream, **({"table_swap_pct": 2.0} if arm == "FD"
                                                                                else {})) for s in du.STREAMS}}
          for arm in ("FD", "FDr")]
    for _ in range(2):
        du.replace(note, du.block(rs))
    text = note.read_text()
    assert text.count(du.START) == 1 and "<!-- results:start -->\nthe results\n<!-- results:end -->" in text
    assert text.index("<!-- results:end -->") < text.index(du.START)
    assert "| 0.0004 | FD | 0 | fea | 3.20% | 11.5 | 70.0 | 30 | 40.0% | +0.800% | +0.050% | +2.000% |" in text
    assert "| 0.0004 | FDr | 0 | geo | 3.20% | 11.5 | 70.0 | 30 | 40.0% | +0.800% | +0.050% | — |" in text


def test_fcgs_geo_channels_lists_subjects_and_the_table_reads_groups(tmp_path, monkeypatch):
    """E074's per-channel description: the probe measures F0, E069's FM and the finished phase-1 arms (results and
    checkpoint); the table gives each channel group's share of G0's bits and each subject's reduction against G0."""
    from gsclab.analysis import fcgs_geo_context as gc
    from gsclab.probes import fcgs_geo_channels as fc

    monkeypatch.setattr(fc, "RUNS", tmp_path)
    for arm, done in (("G0", True), ("G1", True), ("G2", False)):
        (tmp_path / f"{arm}_seed0").mkdir()
        (tmp_path / f"{arm}_seed0" / "checkpoint.pt").write_text("x")
        if done:
            (tmp_path / f"{arm}_seed0" / "results.json").write_text("{}")
    assert [n for n, _ in fc.subjects()] == ["F0", "E069_FM", "G0", "G1"] and len(fc.CHANNELS) == 8
    g0 = {"name": "G0", "dev": {"a": [10.0, 5, 5, 5, 5, 5, 5, 5], "b": [10.0, 5, 5, 5, 5, 5, 5, 5]}}
    g1 = {"name": "G1", "dev": {"a": [10.0, 5, 5, 5, 4, 4, 4, 4], "b": [10.0, 5, 5, 5, 4, 4, 4, 4]}}
    lines = gc.channel_table({"G0": g0, "G1": g1})
    assert lines[0].startswith("| 対象 | 不透明度（G0の22.2%） | スケール（G0の33.3%） | 回転（G0の44.4%） |")
    assert lines[2] == "| G1 | +0.00% | +0.00% | +20.00% |"


def test_fcgs_geo_heldout_arms_and_a_decoder_s_group_output(monkeypatch):
    """E074 phase 2's arms: VM / VD / VR take V*'s channel groups and geometry with the MLP, learnt dictionary and
    frozen table; G0 stays; V* must be a context arm; phase 1's arms are untouched. A decoder's one-group output
    (group_output) is GeoExtra.forward's columns of that group, every form and grouping."""
    import pytest
    import torch

    from gsclab import fcgs_geo as fg
    from gsclab import fcgs_geo_heldout as fh
    from gsclab import fcgs_geo_train as ft

    monkeypatch.setattr(ft, "ARMS", dict(ft.ARMS))
    phase1 = dict(ft.ARMS)
    assert fh.arms("G3") == {"G0": ("mlp", "none", False), "VM": ("mlp", "cc3", True), "VD": ("dict", "cc3", True),
                             "VR": ("dict_frozen", "cc3", True)}
    with pytest.raises(ValueError):
        fh.arms("G0")
    fh.register({"v_star": "G1e"})
    assert ft.ARMS["VD"] == ("dict", "cc8", False) and all(ft.ARMS[a] == v for a, v in phase1.items())
    torch.manual_seed(0)
    r = {"ctx": torch.randn(7, 123), "hyper": torch.randn(7, 16), "x": torch.randn(7, 8), "g": torch.randn(7, 24)}
    for form in ("mlp", "dict", "dict_frozen"):
        for groups in ("none", "cc3", "cc8"):
            extra = fg.GeoExtra(form, groups, groups != "none", width=32, entries=8, heads=4, seed=3)
            full = extra(r)
            for j, cols in enumerate(fg.GROUPS[groups]):
                one = fh.group_output(extra, r, j)
                assert all(torch.equal(f[:, cols], o) for f, o in zip(full, one)), (form, groups, j)


def test_fcgs_counted_bits_passes_the_extra_component_s_outputs():
    """gsclab.fcgs_counted_bits.outputs is Extra's and GeoExtra's forward, to the last bit: every stream, form and grouping."""
    import torch

    from gsclab import fcgs_counted_bits as cb
    from gsclab import fcgs_dict as fd
    from gsclab import fcgs_geo as fg

    torch.manual_seed(1)
    kinds = [(stream, fd.Extra(stream, form, width=32, entries=8, heads=4, seed=3)) for stream in fd.STREAMS for form in ("mlp", "dict")]
    kinds += [("geo", fg.GeoExtra(form, groups, geometry, width=32, entries=8, heads=4, seed=3))
              for form in ("mlp", "dict", "dict_frozen") for groups in ("none", "cc3", "cc8") for geometry in (False, True)]
    for stream, extra in kinds:
        ctx, hyper, channels = fd.SIZES[stream]
        r = {"ctx": torch.randn(9, ctx), "hyper": torch.randn(9, hyper), "x": torch.randint(-3, 4, (9, channels)).float()}
        if getattr(extra, "use_geometry", False):
            r["g"] = torch.randn(9, fg.GEOMETRY_DIM)
        with torch.no_grad():
            assert all(torch.equal(a, b) for a, b in zip(extra(r), cb.outputs(extra, r, cb.places(extra, "cpu")))), (stream, extra.form)


def test_fcgs_counted_bits_loads_the_next_scene_while_one_is_measured():
    """`ahead` gives the items in order with what was loaded for each, loads one item ahead at most and only where the two are small enough
    together, and hands on a loader's error."""
    import threading

    from gsclab import fcgs_counted_bits as cb

    def run(most):
        loaded, seen = [], []
        for item, value in cb.ahead([3, 1, 2, 9], lambda i: loaded.append((i, threading.current_thread() is threading.main_thread())) or i * 10,
                                    lambda i: i, most):
            seen.append((item, value))
            assert len(loaded) <= len(seen) + 1
        assert seen == [(3, 30), (1, 10), (2, 20), (9, 90)]
        return loaded

    assert run(100) == [(3, True), (1, False), (2, False), (9, False)]
    assert run(4) == [(3, True), (1, False), (2, False), (9, True)]
    assert run(0) == [(3, True), (1, True), (2, True), (9, True)]
    assert list(cb.ahead([], None)) == []

    def broken(i):
        if i == 1:
            raise OSError("gone")
        return i

    for most in (0, 9):
        got = []
        with pytest.raises(OSError, match="gone"):
            for item, value in cb.ahead([0, 1, 2], broken, most=most):
                got.append(item)
        assert got == [0]


def test_fcgs_counted_bits_keeps_a_part_s_geometry(tmp_path, monkeypatch):
    """The features kept in a file are the ones computed, and are used for the same positions and the same code only."""
    import torch

    from gsclab import fcgs_counted_bits as cb
    from gsclab import fcgs_geo as fg
    from gsclab import fcgs_geo_train as ft

    g = torch.Generator().manual_seed(2)
    a, b = torch.randn(60, 3, generator=g), torch.randn(60, 3, generator=g)
    asked = []
    real = ft.part_geometry
    monkeypatch.setattr(ft, "part_geometry", lambda xyz, threads: asked.append(1) or real(xyz, threads))
    file = tmp_path / "kept" / "scene_0.pt"
    want = real(a, 1)
    assert torch.equal(cb.geometry_of(a, 1, None), want) and not file.exists() and len(asked) == 1
    assert torch.equal(cb.geometry_of(a, 1, file), want) and len(asked) == 2
    assert torch.equal(cb.geometry_of(a, 1, file), want) and len(asked) == 2                  # read
    assert torch.equal(cb.geometry_of(b, 1, file), real(b, 1)) and len(asked) == 3            # other positions
    assert torch.equal(cb.geometry_of(b, 1, file), real(b, 1)) and len(asked) == 3
    other = tmp_path / "fcgs_geo.py"
    other.write_text("other code")
    monkeypatch.setattr(fg, "__file__", str(other))
    assert torch.equal(cb.geometry_of(b, 1, file), real(b, 1)) and len(asked) == 4
    assert [f.name for f in file.parent.iterdir()] == ["scene_0.pt"]


def test_fcgs_geo_heldout_analysis_applies_the_note_s_rule(tmp_path, monkeypatch):
    """E074 phase 2's block: main symbols = FM's fea and feq + the arm's geo; E069's savings and 1-4; H74-C (VM vs
    G0) and H74-D (VD vs VM and VD vs VR) only once all 24 runs and FM's 6 are in; the three branches; the speed
    rule; a scene whose Gaussians differ from FM's is reported; phase 1's runs stand for G0 and VM at 4e-4, seed 0."""
    from gsclab.analysis import fcgs_geo_heldout as gh

    monkeypatch.setattr(gh, "PHASE2", tmp_path)
    monkeypatch.setattr(gh, "EXPLORE", tmp_path / "explore")
    scenes = [f"{i:064x}" for i in range(100)]

    def write(arm, lam, seed, geo_factor, gaussians=1000):
        out = tmp_path / "heldout" / f"lmb{lam}" / f"{arm}_seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        per = {}
        for i, s in enumerate(scenes):
            wobble = 1 + 0.002 * ((i * 7) % 5 - 2)
            geo = {"ideal": 1000.0 * geo_factor * wobble, "coded": 1001.0 * geo_factor * wobble, "rows": gaussians}
            per[s] = {"geo": geo, "gaussians": gaussians}
            if arm == "FM":
                per[s].update(fea={"ideal": 1500.0, "coded": 1502.0}, feq={"ideal": 500.0, "coded": 501.0})
        (out / "results.json").write_text(json.dumps({"fcgs_geo": {"heldout": per}}))

    def arms(factors):
        for lam in gh.LAMBDAS:
            for seed in gh.SEEDS:
                for arm, f in factors.items():
                    write(arm, lam, seed, f)

    arms({"FM": 1.0, "G0": 1.0, "VM": 0.98, "VD": 0.97, "VR": 0.985})
    runs, mismatches = gh.heldout_runs(tmp_path / "heldout")
    assert not mismatches and set(runs[("VM", "0.0004", 1)][scenes[0]]) == {"fea", "feq", "geo", "gaussians"}
    h = gh.hypotheses(runs)
    vm = h[("VM", "G0")]
    assert h["complete"] and vm["rule"]["met"] and abs(vm["rule"]["mean"] - 100 * 20 / 3000) < 0.01
    assert h[("VD", "VM")]["rule"]["small"] and not h["H74-D"] and h["H74-C"]
    assert "VMの問い合わせの上で" in gh.next_step(h)
    arms({"VD": 0.95})
    h = gh.hypotheses(gh.heldout_runs(tmp_path / "heldout")[0])
    assert h["H74-C"] and h["H74-D"] and "項目の役割" in gh.next_step(h)
    arms({"VM": 1.0})
    h = gh.hypotheses(gh.heldout_runs(tmp_path / "heldout")[0])
    assert not h["H74-C"] and "元の問い合わせの上で" in gh.next_step(h)
    write("VR", "0.0016", 1, 0.985, gaussians=999)
    assert gh.heldout_runs(tmp_path / "heldout")[1] == [f"VR lmb0.0016 seed1 {s[:12]}" for s in scenes]
    (tmp_path / "heldout" / "lmb0.0016" / "VR_seed1" / "results.json").unlink()
    h = gh.hypotheses(gh.heldout_runs(tmp_path / "heldout")[0])
    assert not h["complete"] and not h["H74-C"] and not h["H74-D"] and gh.next_step(h) == "runが揃ってから読む。"
    sp = {"arm": "VM", "reference_arm": "G0", "repeats": 3, "ratio": 1.5, "all_equal": True,
          "subjects": {"VM": {"seconds": 3.0, "geometry_seconds": 1.0, "dev": {"a": {}}},
                       "G0": {"seconds": 2.0, "geometry_seconds": 0.0, "dev": {"a": {}}}}}
    assert "実用の範囲" in gh.speed_line({"H74-C": True}, sp)
    assert "2倍を超える" in gh.speed_line({"H74-C": True}, dict(sp, ratio=3.0))
    assert "実用" not in gh.speed_line({"H74-C": False}, sp)
    assert gh.training_dir("VM", "0.0004", 0, "G3") == tmp_path / "explore" / "G3_seed0"
    assert gh.training_dir("G0", "0.0004", 1, "G3") == tmp_path / "lmb0.0004" / "G0_seed1"
    text = gh.block(tmp_path)
    assert "VM vs G0" in text and "（runが揃っていない）" in text and "G0 vs FM" in text


def test_fcgs_scene_adapt_fits_each_adjustment_from_the_identity():
    """E075's probe on synthetic geo rows whose symbols sit 2 steps above every component's mean: S starts at the
    base (identity) and lowers the bits on the fitted rows and on the others; T and both C's exist only with an extra
    component, with their numbers' counts; the bits are summed chunk by chunk as at once."""
    import torch

    from gsclab.fcgs_dict import Extra
    from gsclab.fcgs_entropy import mixture_bits
    from gsclab.probes import fcgs_scene_adapt as fa

    torch.manual_seed(0)

    def rows(n):
        return {"ctx": torch.randn(n, 123), "hyper": torch.randn(n, 16),
                "x": torch.round(torch.randn(n, 8) * 0.5) + 2.0, "q": torch.ones(n, 8)}

    def comps(r):
        n = r["x"].shape[0]
        return [(torch.zeros(n, 8), torch.ones(n, 8), torch.zeros(n, 8)),
                (torch.zeros(n, 8), 2 * torch.ones(n, 8), torch.zeros(n, 8))]

    a, b = rows(3000), rows(3000)
    ca, cb = comps(a), comps(b)
    whole = mixture_bits(a["x"], *[[c[i] for c in ca] for i in range(3)], a["q"]).sum().item()
    assert abs(fa.total_bits(a, ca) - whole) < 1e-3 * whole
    out = fa.adjust_stream(a, b, ca, cb, None, steps=300)
    assert set(out) == {"base", "S"} and out["S"]["params"] == 8 * (2 + 2)
    assert out["S"]["curve"][0] * 3000 > 0.999 * out["base"]["A"]
    assert out["S"]["A"] < 0.8 * out["base"]["A"] and out["S"]["B"] < 0.8 * out["base"]["B"]
    extra = fa.frozen_copy(Extra("geo", "mlp", width=16, entries=4, heads=2, seed=1))
    out = fa.adjust_stream(a, b, ca, cb, extra, steps=5)
    assert set(out) == {"base", "S", "T", "C0.0001", "C0.001"}
    assert out["S"]["params"] == 8 * (2 + 3) and out["T"]["params"] == 16
    assert out["C0.001"]["params"] == sum(p.numel() for p in extra.parameters())
    assert all(not p.requires_grad for p in extra.parameters())


def test_fcgs_scene_adapt_block_reads_the_note_s_cases(tmp_path):
    """E075's block: savings on A and B, the 8-bit share of the part's stream, net = A - share, the main symbols'
    net; the reading on FM: S or T net >= 0.5 % in a stream -> small; else C's better rate on B >= 0.5 % -> upper
    only; else little; nothing before FM's 20 scenes."""
    from gsclab.analysis import fcgs_scene_adapt as sa

    def report(base, scene, cut):
        streams = {}
        for s in sa.STREAMS:
            st = {"base": {"A": 1000.0, "B": 1000.0, "params": 0}, "part_bits_estimate": 1e6,
                  "rows": {"A": 10, "B": 10, "part": 1000}}
            for adj in sa.ADJUSTMENTS[base]:
                a = cut.get((adj, s), 0.0)
                st[adj] = {"A": 1000.0 * (1 - a), "B": 1000.0 * (1 - a / 2), "params": 100}
            streams[s] = st
        return {"base": base, "scene": scene, "streams": streams}

    def write(cut, n=20):
        for p in tmp_path.glob("*.json"):
            p.unlink()
        for i in range(n):
            for base in ("F0", "FM"):
                (tmp_path / f"{base}_{i:012d}.json").write_text(json.dumps(report(base, f"{i:064d}", cut)))

    write({("T", "geo"): 0.006})
    sm = sa.summary(sa.reports(tmp_path))
    v = sm[("FM", "T", "geo")]
    assert abs(v["A"]["mean"] - 0.6) < 1e-9 and abs(v["B"]["mean"] - 0.3) < 1e-9
    assert abs(v["share"]["mean"] - 0.08) < 1e-9 and abs(v["net"]["mean"] - 0.52) < 1e-9
    assert abs(sm[("FM", "T", "main")]["net"]["mean"] - (0.6 * 1e4 - 3 * 800) / 3e6 * 100) < 1e-9
    assert sa.reading(sm) == {"case": "small", "small": [("T", "geo")], "upper": [],
                              "best_c": {s: "C0.0001" for s in sa.STREAMS}}
    write({("C0.001", "feq"): 0.012})
    out = sa.reading(sa.summary(sa.reports(tmp_path)))
    assert out["case"] == "upper_only" and out["upper"] == ["feq"] and out["best_c"]["feq"] == "C0.001"
    write({("S", "fea"): 0.004})
    assert sa.reading(sa.summary(sa.reports(tmp_path)))["case"] == "little"
    write({("S", "fea"): 0.004}, n=19)
    assert sa.reading(sa.summary(sa.reports(tmp_path))) == {}
    assert "FMの20シーンが揃ってから" in sa.block(sa.reports(tmp_path))


def test_fcgs_shape_room_correction_starts_at_the_base_and_recovers_a_laplace_shape():
    """E076's probe on synthetic symbols drawn from a discretised Laplace (std 3) but predicted by a Gaussian of the
    same std: the identity correction gives the base bits exactly; R0 fitted on one set saves most of the ideal gain
    (about 0.099 bits a symbol) on another set; the cells and their counts per family; FCGS's float32 bits agree."""
    import math

    import torch

    from gsclab.fcgs_entropy import mixture_bits
    from gsclab.probes import fcgs_shape_room as sr

    torch.manual_seed(0)

    def data(n, c=4, sigma=3.0):
        x = torch.round(torch.distributions.Laplace(0.0, sigma / math.sqrt(2)).sample((n, c)))
        q = torch.ones(n, c)
        comps = [(torch.zeros(n, c), sigma * torch.ones(n, c), torch.zeros(n, c))] * 2
        ends = sr.symbol_ends(comps, x, q, rows=1000)
        ends["components"] = 2
        fcgs = mixture_bits(x, *[[cc[i] for cc in comps] for i in range(3)], q).double().sum().item()
        return ends, fcgs

    a, fcgs_a = data(8000)
    b, _ = data(8000)
    base_a = sr.base_bits(a["u_lo"], a["u_hi"]).sum().item()
    base_b = sr.base_bits(b["u_lo"], b["u_hi"]).sum().item()
    assert abs(fcgs_a - base_a) < 1e-3 * base_a
    assert set(a["bin"].unique().tolist()) == {4}                      # std 3 over q 1: the bin (2, 4], index 4
    for family, n_cells in (("R0", 4), ("R1", 4 * sr.BINS), ("R2", 4 * sr.BINS * 2)):
        chunks, n, _ = sr.chunks_of([a], family, "cpu")
        assert n == n_cells
        assert abs(sr.corrected_bits(sr.Correction(n, "cpu"), chunks) - base_a) < 1e-9 * base_a
    chunks, n, wide = sr.chunks_of([a], "R1", "cpu", split_wide=True)
    g, curve = sr.fit(chunks, n, wide, steps=200)
    assert int(g.fitted.sum()) == 4 and curve[-1] < curve[0]
    gain = (base_b - sr.scene_bits(g, b, "R1", "cpu")) / b["u_lo"].numel()
    assert 0.07 < gain < 0.11 and sr.deviation(g) > 0.05
    unfitted = sr.Correction(n, "cpu")
    assert torch.allclose(torch.softmax(g.theta[~g.fitted], -1), torch.softmax(unfitted.theta[~g.fitted], -1))


def test_fcgs_shape_room_block_reads_the_note_s_cases(tmp_path):
    """E076's block: held-out savings per family and stream, the main symbols' saving with each stream scaled to its
    part; the reading on FM with the larger of R1 and R2: >= 0.5 % and > 2 SE -> room; >= 0.1 % -> small (also
    >= 0.5 % within 2 SE); else none; nothing before FM's 20 scenes."""
    import json

    from gsclab.analysis import fcgs_shape_room as sr

    def report(base, cut, noise=0.0, scenes=20):
        out = {"base": base, "scenes": {}, "fits": {}}
        for i in range(scenes):
            streams = {}
            for s in sr.STREAMS:
                c = cut * (1 + (noise if i % 2 else -noise))
                streams[s] = {"rows": 100, "channels": 8, "part_rows": 1000, "fcgs_bits": 1000.0, "base_bits": 1000.0,
                              "spread_share": [0.125] * 8, "heaviest_share": [0.5, 0.5],
                              "held_out": {"R0": 1000.0, "R1": 1000.0 * (1 - c / 100), "R2": 1000.0 * (1 - c / 200)},
                              "in_sample": {"R0": 1000.0, "R1": 1000.0 * (1 - c / 100), "R2": 1000.0}}
            out["scenes"][f"s{i:02d}"] = {"gaussians": 1000, "fold": int(i >= scenes // 2), "streams": streams}
        for s in sr.STREAMS:
            for f in sr.FAMILIES:
                for k in (0, 1):
                    out["fits"][f"{s}/{f}/fold{k}"] = {"deviation_bits": 0.01}
        return out

    def run(fm, f0=None):
        for b in sr.BASES:
            (tmp_path / f"{b}.json").unlink(missing_ok=True)
        (tmp_path / "FM.json").write_text(json.dumps(fm))
        if f0 is not None:
            (tmp_path / "F0.json").write_text(json.dumps(f0))
        rs = sr.reports(tmp_path)
        return sr.reading(sr.summary(rs)), sr.block(rs)

    out, text = run(report("FM", 0.8), report("F0", 0.3))
    assert out["case"] == "room" and out["family"] == "R1" and abs(out["mean"] - 0.8) < 1e-9
    assert "| FM | R1 |" in text and "| F0 | R2 |" in text and "20/20" in text and "余地がある" in text
    assert run(report("FM", 0.3))[0]["case"] == "small"
    assert run(report("FM", 0.6, noise=8.0))[0]["case"] == "small"          # >= 0.5 % but within 2 SE
    assert run(report("FM", 0.05))[0]["case"] == "none"
    assert run(report("FM", 0.8, scenes=12))[0] == {}
    assert "probeの報告がまだない" in sr.block({})


def test_fcgs_shape_room_hand_gradient_matches_autograd_with_wide_symbols():
    """E076's fit: the hand gradient (scatter sums; near-certain symbols summed per cell to first order) equals
    autograd's gradient of the exact bits, at the identity and after some steps; the wide symbols are kept out of
    the chunks but counted for the cells' minimum."""
    import torch

    from gsclab.probes import fcgs_shape_room as sr

    torch.manual_seed(1)
    n, c = 10000, 3
    lo = torch.rand(n, c, dtype=torch.float64) * 0.9
    hi = lo + torch.rand(n, c, dtype=torch.float64) * 0.1
    wide = torch.rand(n, c) < 0.3                                   # near-certain symbols: span every interval
    lo[wide] = torch.rand(int(wide.sum()), dtype=torch.float64) * 1e-5
    hi[wide] = 1 - torch.rand(int(wide.sum()), dtype=torch.float64) * 1e-5
    d = {"u_lo": lo, "u_hi": hi, "bin": torch.randint(0, 2, (n, c), dtype=torch.uint8),
         "heaviest": torch.zeros(n, c, dtype=torch.uint8), "components": 2}
    every, cells, _ = sr.chunks_of([d], "R1", "cpu")
    split, _, w = sr.chunks_of([d], "R1", "cpu", split_wide=True)
    assert sum(ch[0].numel() for ch in split) + int(w["count"].sum()) == n * c == sum(ch[0].numel() for ch in every)
    assert int(w["count"].sum()) == int(wide.sum())
    g = sr.Correction(cells, "cpu")
    for shift in (0.0, 0.3):
        with torch.no_grad():
            g.theta += shift * torch.randn_like(g.theta)
        g.theta.requires_grad_(True)
        g.theta.grad = None
        loss = sum(-torch.log(torch.clamp(g.mass(ch), min=sr.FLOOR)).sum() for ch in every)
        loss.backward()
        hand, bits = sr.gradient(g, split, w)
        assert torch.allclose(hand, g.theta.grad, rtol=1e-4, atol=1e-6 * float(g.theta.grad.abs().max()))
        assert abs(bits - sr.corrected_bits(g, every)) < 1e-4 * bits
        g.theta.requires_grad_(False)
    fitted, curve = sr.fit(split, cells, w, steps=50)
    assert curve[-1] < curve[0] and int(fitted.fitted.sum()) == 3 * 2              # 3 channels x the 2 bins used


def test_fcgs_token_extra_starts_as_e069_s_and_a_fitted_token_lowers_the_bits():
    """E077's pieces on synthetic geo rows: a TokenExtra of a seed starts with E069's Extra of that seed (and a zero
    token's shift is the projection's bias only); FixedToken gives E069's extra interface; quantise sends 8 bits a
    number of the token's own scale (plus the scale's 16 bits); fitting the token alone (the networks frozen) lowers
    the rows' bits."""
    import torch

    from gsclab.fcgs_dict import Extra
    from gsclab.fcgs_token import FixedToken, TokenExtra, fit_token, quantise, token_bits

    plain = Extra("geo", "mlp", width=16, entries=4, heads=2, seed=3)
    tok = TokenExtra("geo", "mlp", width=16, entries=4, heads=2, seed=3, token_dim=5)
    for name, prm in plain.state_dict().items():
        assert torch.equal(prm, tok.state_dict()[name])
    assert set(tok.state_dict()) - set(plain.state_dict()) == {"token_in.weight", "token_in.bias"}
    torch.manual_seed(0)
    n = 512
    r = {"ctx": torch.randn(n, 123), "hyper": torch.randn(n, 16), "x": torch.round(torch.randn(n, 8) * 2.0) + 3.0,
         "q": torch.ones(n, 8)}
    with torch.no_grad():
        assert torch.all(tok.token_in.bias == 0)
        a = tok(dict(r, token=torch.zeros(n, 5)))                       # a zero token: E069's Extra exactly
        assert all(torch.allclose(x, y) for x, y in zip(a, plain(r)))
        tok.token_in.weight.zero_()
        b = FixedToken(tok, torch.ones(5))(r)
        assert all(torch.allclose(x, y) for x, y in zip(a, b))        # a zero projection: the token changes nothing
    ints, values = quantise(torch.tensor([-0.09, -0.04, 0.0, 0.003, 0.04, 0.06]))
    assert ints.tolist()[0] == 0 and ints.tolist()[2] == 127 and max(ints.tolist()) <= 254
    assert torch.allclose(values, torch.tensor([-0.09, -0.04, 0.0, 0.003, 0.04, 0.06]), atol=0.09 / 254 + 1e-4)
    assert token_bits(32) == 32 * 8 + 16
    tok = TokenExtra("geo", "mlp", width=16, entries=4, heads=2, seed=3, token_dim=5)
    for prm in tok.parameters():
        prm.requires_grad_(False)

    class Model:                                     # FCGS's geo components: one wide Gaussian, as a stand-in
        pass

    import gsclab.fcgs_token as ft
    real = ft.fcgs_components
    ft.fcgs_components = lambda model, stream, rr: [(torch.zeros_like(rr["x"]), 10 * torch.ones_like(rr["x"]),
                                                     torch.zeros_like(rr["x"]))]
    try:
        z, curve = fit_token(Model(), "geo", tok, r, steps=60, lr=5e-2)
    finally:
        ft.fcgs_components = real
    assert z.shape == (5,) and curve[-1] < curve[0]


def test_fcgs_token_analysis_reads_phase_one(tmp_path):
    """E077's phase-1 block: B = main ideal + token bits; savings per scene; A (FMt vs FM >= 0.5 % and > 2 SE), B
    (FMt vs FMpT >= 0.25 %), P (FMpT vs FM, mean over seeds, >= 0.5 % and > 2 SE) choose phase 2: trained, posthoc
    or none; nothing before the seven runs are in."""
    import json

    from gsclab.analysis import fcgs_token as at

    def write(path, cut, token=0, key="fcgs_token", field="scenes", n=20, noise=0.0):
        path.mkdir(parents=True, exist_ok=True)
        scenes = {}
        for i in range(n):
            c = cut * (1 + (noise if i % 2 else -noise))
            scenes[f"s{i:02d}"] = {s: {"ideal": 1000.0 * (1 - c / 100), "rows": 10, "token_bits": token}
                                   for s in at.STREAMS}
        (path / "results.json").write_text(json.dumps({key: {field: scenes}}))

    def setup(fmt, fmpt, extra=None):
        for arm in at.PLAIN:
            for seed in (0, 1):
                write(tmp_path / "e069" / f"{arm}_seed{seed}_80k", 0.0, key="fcgs", field="dev")
        for arm in at.POSTHOC:
            for seed in (0, 1):
                write(tmp_path / "e077" / f"{arm}_seed{seed}", fmpt)
        if fmt is not None:
            write(tmp_path / "e077" / "FMt_seed0", fmt, field="dev", **(extra or {}))
        else:
            (tmp_path / "e077" / "FMt_seed0" / "results.json").unlink(missing_ok=True)
        return at.runs(tmp_path / "e077", tmp_path / "e069")

    rs = setup(1.0, 0.6)
    out = at.reading(rs)
    assert out["phase2"] == "trained" and abs(out["A"]["mean"] - 1.0) < 1e-9
    assert abs(out["B"]["mean"] - 100 * (0.994 - 0.99) / 0.994) < 1e-9
    text = at.block(rs)
    assert "学ぶToken" in text and "| FMt vs FM（seed 0） |" in text
    assert at.reading(setup(0.7, 0.6))["phase2"] == "posthoc"                 # B fails (0.1 %), P holds
    assert at.reading(setup(0.3, 0.2))["phase2"] == "none"
    assert at.reading(setup(1.0, 0.6, {"noise": 30.0}))["phase2"] == "posthoc"  # A within 2 SE
    rs = setup(1.0, 0.6, {"token": 1.0})
    assert abs(at.savings(rs[("FM", 0)], rs[("FMt", 0)])["s00"] - 100 * (3000 - 2970 - 3) / 3000) < 1e-9
    assert at.reading(setup(None, 0.6)) == {} and "揃ってから" in at.block(setup(None, 0.6))


def test_fcgs_token_analysis_applies_phase_two_s_rule(tmp_path):
    """E077's phase 2: B = main bits + token bits, s_i averaged over (lambda, seed) pairs; E069's 1-4; H77-T (FMpT vs
    FM) and H77-D (FDpT vs FMpT and vs FDrpT); nothing is called before the 24 runs are in; the coded rows use the
    coder's bits plus the tokens'."""
    import json

    from gsclab.analysis import fcgs_token as at

    def write(arm, lam, seed, cut, token=0.0, n=100, noise=0.0):
        path = tmp_path / f"lmb{lam}" / f"{arm}_seed{seed}"
        path.mkdir(parents=True, exist_ok=True)
        scenes = {}
        for i in range(n):
            c = cut * (1 + (noise if i % 2 else -noise))
            scenes[f"h{i:03d}"] = {s: {"ideal": 1000.0 * (1 - c / 100), "coded": 1001.0 * (1 - c / 100), "rows": 10,
                                       "token_bits": token} for s in at.STREAMS}
        key = "fcgs" if arm == "FM" else "fcgs_token"
        (path / "results.json").write_text(json.dumps({key: {"arm": arm, "scenes": scenes}}))

    def setup(cuts, tokens=1.0, skip=None, lam_cut=None):
        for arm in at.PHASE2_ARMS:
            for lam in at.LAMBDAS:
                for seed in at.SEEDS:
                    if (arm, lam, seed) == skip:
                        (tmp_path / f"lmb{lam}" / f"{arm}_seed{seed}" / "results.json").unlink(missing_ok=True)
                        continue
                    cut = cuts[arm] if lam_cut is None or lam != lam_cut[0] or arm != lam_cut[1] else lam_cut[2]
                    write(arm, lam, seed, cut, 0.0 if arm == "FM" else tokens)
        return at.phase2_runs(tmp_path)

    rs = setup({"FM": 0.0, "FMpT": 0.8, "FDpT": 0.8, "FDrpT": 0.8})
    h = at.hypotheses(rs)
    want = 100 * (3000 - (3000 * 0.992 + 3)) / 3000
    assert h["complete"] and h["H77-T"] and not h["H77-D"]
    assert abs(h[("FMpT", "FM")]["rule"]["mean"] - want) < 1e-9
    assert abs(h[("FDpT", "FMpT")]["rule"]["mean"]) < 1e-9 and not h[("FDpT", "FMpT")]["rule"]["c1"]
    coded = at.heldout_savings(rs, "FM", "FMpT", key="coded")
    assert abs(sum(coded["scenes"].values()) / 100 - 100 * (3003 - (3003 * 0.992 + 3)) / 3003) < 1e-9
    text = at.block2(rs, {"FMpT": True, "FDpT": True, "FDrpT": None})
    assert "**H77-T**（FMpT vs FM）：成り立つ" in text and "FDpT 一致" in text and "FDrpT まだ" in text
    assert "（算術符号）" in text and "0.0016 8/8" in text
    rs = setup({"FM": 0.0, "FMpT": 0.8, "FDpT": 1.6, "FDrpT": 0.8})
    assert at.hypotheses(rs)["H77-D"]
    rs = setup({"FM": 0.0, "FMpT": 0.8, "FDpT": 1.6, "FDrpT": 0.8}, lam_cut=("0.0016", "FDpT", 0.4))   # c3 fails
    r = at.hypotheses(rs)[("FDpT", "FMpT")]["rule"]
    assert r["c1"] and r["c2"] and not r["c3"] and not at.hypotheses(rs)["H77-D"]
    rs = setup({"FM": 0.0, "FMpT": 0.3, "FDpT": 0.3, "FDrpT": 0.3})                       # 1-3 only
    r = at.hypotheses(rs)[("FMpT", "FM")]["rule"]
    assert r["small"] and not r["met"] and not at.hypotheses(rs)["H77-T"]
    rs = setup({"FM": 0.0, "FMpT": 0.8, "FDpT": 1.6, "FDrpT": 0.8}, skip=("FM", "0.0004", 1))
    h = at.hypotheses(rs)
    assert not h["complete"] and not h["H77-T"] and "runが揃っていない" in at.block2(rs)
    for p in tmp_path.glob("lmb*/*/results.json"):
        p.unlink()
    assert "0.0004 0/8" in at.block2(at.phase2_runs(tmp_path))


def test_fcgs_train_heldout_lists_a_draw_s_scenes(tmp_path):
    """The no-token reference on a held-out draw reads the draw's file (a repository-relative or absolute path) in
    its order; `limit` keeps the first scenes."""
    import json

    from gsclab import fcgs_train_heldout as th
    from gsclab.dl3dv_gs import ply_path

    draw = tmp_path / "draw.json"
    rows = [{"scene_id": f"{i:064x}", "subset": "1K"} for i in (3, 1, 2)]
    draw.write_text(json.dumps({"scenes": rows}))
    assert th.scene_list({"scene_set": str(draw)}) == [ply_path("1K", r["scene_id"]) for r in rows]
    assert th.scene_list({"scene_set": str(draw), "limit": 2}) == [ply_path("1K", r["scene_id"]) for r in rows[:2]]


def test_dl3dv_imgs_lists_e069_s_scenes_in_order_and_keeps_only_the_expected_members():
    from gsclab import dl3dv_imgs as di

    if not di.E069_MANIFEST.exists():
        pytest.skip("no E069 manifest on this machine")
    from gsclab.fcgs_train import splits

    s = splits()
    want = [(p.parents[3].name, p.parents[2].name) for p in s["dev"] + s["train"]]
    assert di.e069_scenes() == want and len(want) == 500
    scene = "abc"
    names = [f"{scene}/", f"{scene}/images/", f"{scene}/images/frame_00001.png", f"{scene}/sparse/0/cameras.bin",
             f"{scene}/sparse/0/images.bin", f"{scene}/sparse/0/points3D.bin", f"{scene}/sparse/0/points3D.ply"]
    keep = di.members(names, scene)
    assert keep == {f"{scene}/images/frame_00001.png": "images/frame_00001.png",
                    f"{scene}/sparse/0/cameras.bin": "sparse/0/cameras.bin",
                    f"{scene}/sparse/0/images.bin": "sparse/0/images.bin",
                    f"{scene}/sparse/0/points3D.bin": "sparse/0/points3D.bin"}
    for bad in (f"{scene}/../x.png", "/etc/passwd", f"{scene}/run.sh", "other/images/frame_00001.png",
                f"{scene}/images/frame_1.png"):
        with pytest.raises(AssertionError):
            di.members(names + [bad], scene)


def test_fcgs_render_views_match_fcgs_s_colmap_reader_and_camera():
    import numpy as np
    import torch

    from gsclab import dl3dv_imgs as di
    from gsclab import fcgs_render as fr
    from gsclab.fcgs_bridge import fcgs

    if not di.E069_MANIFEST.exists():
        pytest.skip("no E069 manifest on this machine")
    subset, scene = di.e069_scenes()[0]
    folder = di.scene_dir(subset, scene)
    if not di.complete(subset, scene):
        pytest.skip("the first dev scene's images are not fetched")
    fcgs()
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras
    from utils.graphics_utils import getProjectionMatrix, getWorld2View2

    infos = readColmapCameras(read_extrinsics_binary(str(folder / "sparse/0/images.bin")),
                              read_intrinsics_binary(str(folder / "sparse/0/cameras.bin")), str(folder / "images"))
    infos = sorted(infos, key=lambda x: x.image_name)              # readColmapSceneInfo's order and split
    want = {"train": [c for i, c in enumerate(infos) if i % 8 != 0], "test": [c for i, c in enumerate(infos) if i % 8 == 0]}
    for split in ("train", "test"):
        got = fr.views(folder, split)
        assert [v.name for v in got] == [c.image_name for c in want[split]]
        for v, c in list(zip(got, want[split]))[:: max(1, len(got) // 7)]:
            assert np.allclose(v.R, c.R) and np.allclose(v.T, c.T) and abs(v.fovx - c.FovX) < 1e-12
            assert abs(v.fovy - c.FovY) < 1e-12 and (v.width, v.height) == c.image.size
            wv, full, centre = fr.matrices(v, "cpu")
            wv0 = torch.tensor(getWorld2View2(c.R, c.T)).transpose(0, 1)
            proj0 = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=c.FovX, fovY=c.FovY).transpose(0, 1)
            full0 = wv0.unsqueeze(0).bmm(proj0.unsqueeze(0)).squeeze(0)
            assert torch.equal(wv, wv0) and torch.allclose(full, full0, rtol=0, atol=1e-6)
            assert torch.allclose(centre, wv0.inverse()[3, :3])


def test_fcgs_render_reconstruct_matches_compress_s_decoded_scene(tmp_path):
    import torch

    from gsclab import dl3dv_imgs as di
    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_render as fr

    if not torch.cuda.is_available() or not di.E069_MANIFEST.exists():
        pytest.skip("needs the GPU and the E069 scenes")
    subset, scene = next((s, c) for s, c in di.e069_scenes() if c.startswith("23a1c8101358"))
    ply = di.DATA / "3DGS" / subset / scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    xyz, fea = fb.read_gaussians(ply)
    xyz, fea = xyz[:60000].clone(), fea[:60000].clone()
    model = fb.codec(0.0004)
    with torch.no_grad():
        want = model.compress(xyz, fea, root_path=str(tmp_path), chunk_size_list=list(fb.CHUNKS), determ_codec=True)
    got = fr.reconstruct(model, xyz, fea, chunk=7000)              # chunks that do not divide the rows
    assert torch.equal(got[0], want[0]) and torch.equal(got[2], want[2][:, 0].bool())
    mask = got[2]
    assert torch.equal(got[1][~mask], want[1][~mask])               # quantised colours and every row's geometry
    assert torch.equal(got[1][:, 48:], want[1][:, 48:])
    err = (got[1][mask, :48] - want[1][mask, :48]).abs()            # the autoencoder's colours: chunked GEMMs
    assert err.max().item() < 1e-3 and (err > 1e-5).float().mean().item() < 1e-3


def test_fcgs_scale_train_cuts_only_the_training_list(monkeypatch):
    from gsclab import fcgs_scale_train as fst
    from gsclab import fcgs_train as ft

    fake = {"dev": ["d0", "d1"], "train": [f"t{i}" for i in range(10)], "test": ["x"]}
    monkeypatch.setattr(ft, "splits", lambda *a, **k: fake)
    cut = fst.limited(4)()
    assert cut == {"dev": ["d0", "d1"], "train": ["t0", "t1", "t2", "t3"], "test": ["x"]}
    with pytest.raises(AssertionError):
        fst.limited(11)()
    seen = {}
    monkeypatch.setattr(ft, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    cfg = ROOT / "configs" / "fcgs" / "e078.yaml"
    fst.main([str(cfg), "train_scenes=3", "width=128"])
    assert seen["argv"] == [str(cfg), "train_scenes=3", "width=128"]       # the override stays in the run's config
    assert ft.splits()["train"] == ["t0", "t1", "t2"]


def test_fcgs_scaling_analysis_pairs_seeds_and_applies_the_readings(tmp_path):
    from gsclab.analysis import fcgs_scaling as fs

    def write(path, factor, noise=0.0):
        path.mkdir(parents=True, exist_ok=True)
        dev = {f"s{i:02d}": {k: {"ideal": 1000.0 * factor * (1 + (noise if i % 2 else -noise))} for k in fs.STREAMS}
               | {"gaussians": 10} for i in range(20)}
        (path / "results.json").write_text(json.dumps({"fcgs": {"dev": dev}}))

    for s in fs.SEEDS:
        write(tmp_path / "e069" / f"FM_seed{s}_80k", 1.0)
    write(tmp_path / "e078" / "W128_seed0", 1.010)
    write(tmp_path / "e078" / "W128_seed1", 1.006)
    write(tmp_path / "e078" / "D240_seed0", 1.001)
    write(tmp_path / "e078" / "D240_seed1", 1.001)
    write(tmp_path / "e078" / "S160_seed0", 0.996)
    rs = fs.runs(tmp_path / "e078", tmp_path / "e069")
    w = fs.increase(rs, "W128")
    assert abs(w["total"] - 0.8) < 1e-9 and w["by_seed"] == pytest.approx([1.0, 0.6]) and w["up"] == 20
    assert fs.reading("W128", w) == "容量で制限されている"
    assert fs.reading("D240", fs.increase(rs, "D240")) == "シーンの数は飽和している"
    assert fs.increase(rs, "S160") is None                       # one seed only
    write(tmp_path / "e078" / "S160_seed1", 0.996)
    rs = fs.runs(tmp_path / "e078", tmp_path / "e069")
    assert fs.reading("S160", fs.increase(rs, "S160")) == "小さい"  # 0.4 % down: between 0.2 and 0.5
    write(tmp_path / "e078" / "W128_seed1", 1.006, noise=0.5)    # scene-wise spread: the mean within 2 SE
    rs = fs.runs(tmp_path / "e078", tmp_path / "e069")
    assert fs.reading("W128", fs.increase(rs, "W128")) == "弱い"
    text = fs.block(rs)
    assert "| W128 |" in text and "| FM（E069） | 0 |" in text


def test_fcgs_joint_passes_give_the_gradients_of_one_autograd_graph(monkeypatch):
    import torch

    from gsclab import dl3dv_imgs as di
    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_joint as fj
    from gsclab import fcgs_render as fr
    from gsclab.fcgs_dict import Extra

    if not torch.cuda.is_available() or not di.E069_MANIFEST.exists():
        pytest.skip("needs the GPU and the E069 scenes")
    subset, scene = next((s, c) for s, c in di.e069_scenes() if c.startswith("23a1c8101358"))
    if not di.complete(subset, scene):
        pytest.skip("the scene's images are not fetched")
    monkeypatch.setattr(fj, "CHUNK", 700)                          # several chunks per part in passes A and D
    fm = fb.fcgs()                                                  # FCGS's network with small grids (same levels)
    model = fm.FCGS(Q=1, resolutions_list=[30, 40, 50], resolutions_list_3D=[7, 8, 9], norm_radius=3).cuda()
    model.load_state_dict(torch.load(fb.FCGS_ROOT / "checkpoints" / "checkpoint_0.0004.pkl", map_location="cuda",
                                     weights_only=True), strict=True)
    ply = di.DATA / "3DGS" / subset / scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    xyz, fea = fb.read_gaussians(ply)
    parts = [fj.fixed_part(model, xyz[:2000], fea[:2000]), fj.fixed_part(model, xyz[2000:3000], fea[2000:3000])]
    extras = {"fea": Extra("fea", "mlp", 32, 16, 2, seed=0).cuda(), "feq": Extra("feq", "mlp", 32, 16, 2, seed=1).cuda()}
    for e in extras.values():                                       # give the extra component some weight
        torch.nn.init.normal_(e.heads_out["logit"][-1].weight, std=0.05)
        torch.nn.init.constant_(e.heads_out["logit"][-1].bias, 0.0)
    params = fj.trainable(model, extras)
    v = fr.views(di.scene_dir(subset, scene), "train")[3]
    view = fr.View(v.name, v.path, v.R, v.T, v.fovx, v.fovy, 98, 54)
    target = torch.rand(3, 54, 98, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5))
    gen = torch.Generator().manual_seed(9)
    p = parts[0]
    rows_fea = fj.sample_rows(p["x56"].shape[0], 300, gen, "cuda")
    rows_feq = fj.sample_rows(p["n"] - p["x56"].shape[0], 200, gen, "cuda")
    args = (model, extras, parts, [view], [target], 0.05, {"mse": 0.8, "ssim": 0.2, "l1": 0.1}, 0, rows_fea, rows_feq, 11)

    for prm in params:
        prm.grad = None
    out = fj.step_loss_and_gradients(*args)
    got = [prm.grad.clone() if prm.grad is not None else torch.zeros_like(prm) for prm in params]
    for prm in params:
        prm.grad = None
    loss = fj.reference_loss(*args)
    loss.backward()
    want = [prm.grad.clone() if prm.grad is not None else torch.zeros_like(prm) for prm in params]
    assert abs(out["loss"] - loss.item()) <= 1e-5 * abs(loss.item())
    total = sum(float(w.norm()) ** 2 for w in want) ** 0.5
    assert total > 0
    for g, w in zip(got, want):
        assert float((g - w).norm()) <= 2e-3 * float(w.norm()) + 1e-6 * total
    names = {id(prm): n for n, prm in model.named_parameters()}
    moved = {names[id(prm)].split(".")[0] for prm, w in zip(params, want) if id(prm) in names and float(w.norm()) > 0}
    assert set(fj.TRANSFORM + fj.FEA_MODEL) <= moved                # every trained module gets a gradient
    for prm in params:                                              # the parts on the CPU (a big scene): the same
        prm.grad = None
    out = fj.step_loss_and_gradients(model, extras, [fj.to(q, "cpu") for q in parts], *args[3:])
    assert abs(out["loss"] - loss.item()) <= 1e-5 * abs(loss.item())
    for prm, w in zip(params, want):
        g = prm.grad if prm.grad is not None else torch.zeros_like(prm)
        assert float((g - w).norm()) <= 2e-3 * float(w.norm()) + 1e-6 * total


def test_fcgs_joint_term_gradients_are_each_term_s_graph_with_parts_on_either_device(monkeypatch):
    """E079's per-term gradients over the transform (gsclab.fcgs_joint.term_gradients) equal one autograd graph per
    term (reference_loss with that term alone), with the parts on the GPU and on the CPU (the probe's way since
    2026-12-15)."""
    import torch

    from gsclab import dl3dv_imgs as di
    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_joint as fj
    from gsclab import fcgs_render as fr

    if not torch.cuda.is_available() or not di.E069_MANIFEST.exists():
        pytest.skip("needs the GPU and the E069 scenes")
    subset, scene = next((s, c) for s, c in di.e069_scenes() if c.startswith("23a1c8101358"))
    if not di.complete(subset, scene):
        pytest.skip("the scene's images are not fetched")
    monkeypatch.setattr(fj, "CHUNK", 700)
    fm = fb.fcgs()
    model = fm.FCGS(Q=1, resolutions_list=[30, 40, 50], resolutions_list_3D=[7, 8, 9], norm_radius=3).cuda()
    model.load_state_dict(torch.load(fb.FCGS_ROOT / "checkpoints" / "checkpoint_0.0004.pkl", map_location="cuda",
                                     weights_only=True), strict=True)
    ply = di.DATA / "3DGS" / subset / scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    xyz, fea = fb.read_gaussians(ply)
    parts = [fj.fixed_part(model, xyz[:2000], fea[:2000]), fj.fixed_part(model, xyz[2000:3000], fea[2000:3000])]
    for prm in model.parameters():                                  # the transform only, as the probe
        prm.requires_grad_(False)
    params = [prm for name in fj.TRANSFORM for prm in getattr(model, name).parameters()]
    for prm in params:
        prm.requires_grad_(True)
    v = fr.views(di.scene_dir(subset, scene), "train")[3]
    view = fr.View(v.name, v.path, v.R, v.T, v.fovx, v.fovy, 98, 54)
    target = torch.rand(3, 54, 98, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5))
    gen = torch.Generator().manual_seed(9)
    rate_part = 1                                                   # not the first part: the index must carry over
    p = parts[rate_part]
    rows_fea = fj.sample_rows(p["x56"].shape[0], 300, gen, "cuda")
    rows_feq = fj.sample_rows(p["n"] - p["x56"].shape[0], 200, gen, "cuda")
    lam = 0.05

    def reference(term):
        for prm in params:
            prm.grad = None
        weights, lam_t = ({}, lam) if term == "rate" else ({term: 1.0}, 0.0)
        fj.reference_loss(model, {}, parts, [view], [target], lam_t, weights, rate_part, rows_fea, rows_feq,
                          11).backward()
        return torch.cat([(prm.grad if prm.grad is not None else torch.zeros_like(prm)).flatten()
                          for prm in params]).cpu()

    want = {t: reference(t) for t in fj.TERMS}
    assert all(float(w.norm()) > 0 for w in want.values())
    for where in (parts, [fj.to(q, "cpu") for q in parts]):
        r = fj.term_gradients(model, {}, where, [view], [target], lam, rate_part, rows_fea, rows_feq, 11, params)
        for t in fj.TERMS:
            g, w = r["gradients"][t], want[t]
            assert float((g - w).norm()) <= 2e-3 * float(w.norm()), (t, float((g - w).norm()), float(w.norm()))
        assert set(r["values"]) == {"rate", "bits_per_gaussian", "mse", "ssim", "l1"}


def test_fcgs_objective_analysis_recovers_known_weights_from_grams():
    import numpy as np

    from gsclab.analysis import fcgs_objective as fo

    rng = np.random.default_rng(0)
    p, s = 400, 64
    base = {t: rng.normal(size=p) for t in ("mse", "ssim", "l1")}

    def record(weights_by_lam):
        out = {"views": 4, "rows": 65536, "parameters": {"encoder": 200, "decoder": 150, "heads": 50}, "grams": {}}
        for lam, (a, b) in weights_by_lam.items():
            vecs = []
            for _ in range(s):
                g = {t: base[t] + 0.3 * rng.normal(size=p) for t in base}
                g["rate"] = -(a * g["mse"] + b * g["ssim"]) + 0.05 * rng.normal(size=p)
                vecs += [g[t] for t in fo.TERMS]
            v = np.stack(vecs)
            grams = {"all": (v @ v.T).tolist()}
            for name, span in (("encoder", slice(0, 200)), ("decoder", slice(200, 350)), ("heads", slice(350, 400))):
                grams[name] = (v[:, span] @ v[:, span].T).tolist()
            out["grams"][lam] = grams
        return out

    rec = record({"0.0001": (1.0, 0.6), "0.0004": (1.0, 0.6), "0.0016": (1.0, 0.6)})
    res = fo.analyse(rec)
    for r in res.values():
        assert r["chosen"] == "F2" and r["forms"]["F2"]["cross_ef"] > 0.9
        assert abs(r["forms"]["F2"]["coefficients"]["mse"] - 1.0) < 0.05
        assert abs(r["forms"]["F2"]["coefficients"]["ssim"] - 0.6) < 0.05
    read = fo.reading(res)
    assert read["estimated"] and read["form"] == "F2" and abs(read["weights"]["ssim"] - 0.6) < 0.05
    assert "推定できた" in fo.block(rec)
    res = fo.analyse(record({"0.0001": (1.0, 0.6), "0.0004": (1.0, 0.6), "0.0016": (3.0, 1.8)}))
    assert not fo.reading(res)["estimated"]                          # the weights differ 3x across lambdas
    small = fo.analyse(record({"0.0001": (1.0, 0.2), "0.0004": (1.0, 0.2), "0.0016": (1.0, 0.2)}))
    assert {r["chosen"] for r in small.values()} == {"F1"}            # SSIM adds < 0.05 of EF: the simpler form


def test_fcgs_joint_analysis_reads_phase_one(tmp_path):
    from gsclab.analysis import fcgs_joint as fa

    def write(arm, j_scale, noise=0.0, bpg=90.0):
        path = tmp_path / f"{arm}_seed0"
        path.mkdir(parents=True, exist_ok=True)
        rate = fa.LAM * bpg / 56
        q = {f"s{i:02d}": {"objective": 0.001 + rate * j_scale * (1 + (noise if i % 2 else -noise)),
                           "bits_per_gaussian": bpg, "psnr": 30.0, "ssim": 0.9, "lpips": 0.3, "fidelity": 0.001}
             for i in range(20)}
        (path / "results.json").write_text(json.dumps({"fcgs_joint": {"dev": {"quality": q}}}))

    for arm in ("FM", "FD", "FDr", "FR", "FRj"):
        write(arm, 1.0)
    write("FMj", 0.990)
    write("FDj", 0.980)            # 1 % of the rate term below FMj, 2 % below FM
    write("FDrj", 0.988)
    r = fa.readings(fa.runs(tmp_path))
    assert abs(r["savings"]["D1"]["mean"] - 1.0) < 1e-9 and r["ok"] == {"D1": True, "D2": True, "J1": True}
    assert r["phase2"] == "D"
    write("FDj", 0.987)            # 0.3 % below FMj: D1 fails; J1 holds (1 %)
    assert fa.readings(fa.runs(tmp_path))["phase2"] == "J"
    write("FMj", 0.999)
    write("FDj", 0.998)
    assert fa.readings(fa.runs(tmp_path))["phase2"] == "none"
    text = fa.block(fa.runs(tmp_path), tmp_path)
    assert "| FDj vs FMj |" in text and "第2段は回さない" in text and "交互作用" in text
    (tmp_path / "FMj_seed0" / "results.json").unlink()
    assert fa.readings(fa.runs(tmp_path)) == {} and "そろってから" in fa.block(fa.runs(tmp_path), tmp_path)


def test_fcgs_knn_room_keys_feed_the_extra_component_s_heads():
    """E081's keys: per channel group, the extra component's heads applied to the group's key give the component's
    own mean, scale and logit (fea's four groups and geo's one)."""
    import torch
    from torch import nn

    from gsclab.fcgs_dict import SIZES, Extra
    from gsclab.probes import fcgs_knn_room as kr

    torch.manual_seed(0)
    for stream in ("fea", "geo"):
        ctx, hyper, channels = SIZES[stream]
        extra = Extra(stream, "mlp", width=16, entries=4, heads=2, seed=1).eval()
        with torch.no_grad():
            for p in extra.heads_out["logit"].parameters():
                p.normal_()                                   # not the start's constant logits
        n = 50
        r = {"ctx": torch.randn(n, ctx), "hyper": torch.randn(n, hyper), "x": torch.randn(n, channels)}
        keys = kr.group_keys(extra, r)
        assert keys.shape == (n, len(extra.groups), 32)
        with torch.no_grad():
            mean, scale, logit = extra(r)
            for j, cols in enumerate(extra.groups):
                y, k = keys[:, j], len(cols)
                assert torch.allclose(extra.heads_out["mean"](y)[:, :k], mean[:, cols], atol=1e-6)
                assert torch.allclose(nn.functional.softplus(extra.heads_out["scale"](y)[:, :k]) + 1e-6,
                                      scale[:, cols], atol=1e-6)
                assert torch.allclose(extra.heads_out["logit"](y)[:, :k], logit[:, cols], atol=1e-6)


def test_fcgs_knn_room_nearest_matches_brute_force():
    """E081's search in chunks smaller than the memory and the queries (one chunk straddles the small memory's end):
    the k nearest rows of the whole memory and of its first rows, as a brute-force search over the (half-precision)
    memory finds them, nearest first."""
    import torch

    from gsclab.probes import fcgs_knn_room as kr

    g = torch.Generator().manual_seed(0)
    memory = (torch.randn(230, 12, generator=g) * 3 + 5).half()
    queries = (torch.randn(37, 12, generator=g) * 3 + 5).half()
    out = kr.nearest(memory, queries, 4, 90, "cpu", key_chunk=40, query_chunk=9)
    full = torch.cdist(queries.double(), memory.double()) ** 2
    for name, limit in (("all", 230), ("small", 90)):
        idx, dist = out[name]
        ref_d, ref_i = torch.topk(full[:, :limit], 4, dim=1, largest=False)
        assert idx.dtype == torch.int32 and torch.equal(idx.long(), ref_i)
        assert torch.allclose(dist.double(), ref_d, rtol=1e-4, atol=1e-3)


def test_fcgs_knn_room_mixed_bits_match_the_mixture_and_keep_near_certain_symbols():
    """E081's bits against a float64 evaluation of -log2((1 - alpha) p_FM + alpha p_X); alpha = 0 gives FM's own
    bits; a near-certain symbol (1 - p_FM = 1e-12, p_FM rounded to 1 in float32) keeps its bits through the
    complement."""
    import math

    import torch

    from gsclab.probes import fcgs_knn_room as kr

    g = torch.Generator().manual_seed(0)
    n, k = 40, 5
    x = torch.randint(-3, 4, (n, 3), generator=g).double()
    q = torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64)
    p_fm = torch.rand(n, 3, generator=g, dtype=torch.float64) * 0.9 + 0.05
    c_fm = 1 - p_fm
    v = torch.randint(-3, 4, (n, k, 3), generator=g).double()
    w = torch.softmax(torch.randn(n, k, generator=g, dtype=torch.float64), -1)
    alpha = torch.tensor([0.1, 0.3, 0.02], dtype=torch.float64)
    h = torch.tensor([0.7, 1.3, 2.0], dtype=torch.float64)

    def phi(z):
        return 0.5 * (1 + torch.erf(z / math.sqrt(2)))

    p_x = (w[:, :, None] * (phi((x[:, None] + q / 2 - v) / h) - phi((x[:, None] - q / 2 - v) / h))).sum(1)
    ref = -torch.log2((1 - alpha) * p_fm + alpha * p_x)
    assert torch.allclose(kr.mixed_bits(x, q, p_fm, c_fm, v, w, alpha, h), ref, atol=1e-9)
    zero = torch.zeros(3, dtype=torch.float64)
    assert torch.allclose(kr.mixed_bits(x, q, p_fm, c_fm, v, w, zero, h), kr.base_bits(p_fm, c_fm), atol=1e-12)
    assert torch.allclose(kr.base_bits(p_fm, c_fm), -torch.log2(p_fm), atol=1e-12)
    pf, cf = torch.tensor([[1 - 1e-12]]), torch.tensor([[1e-12]])
    assert pf.item() == 1.0
    assert abs(kr.base_bits(pf, cf).item() - 1e-12 / math.log(2)) < 1e-18


def test_fcgs_knn_room_fit_uses_a_memory_that_holds_the_symbol_and_not_a_random_one():
    """E081's fit on a toy memory: each dev row's nearest entry holds its symbols (the other 15 hold random ones,
    farther), FM gives every symbol 1/21: fitted on one scene, X saves most bits on the other; R (random entries,
    equal weights) saves almost nothing; the fitted parameters are reported."""
    import torch

    from gsclab.probes import fcgs_knn_room as kr

    g = torch.Generator().manual_seed(0)
    m, n, c, k = 1000, 400, 2, kr.K
    values = torch.randint(-10, 11, (m, c), generator=g).float()
    holder = torch.randint(0, m, (n,), generator=g)
    idx = torch.randint(0, m, (n, k), generator=g)
    idx[:, 0] = holder
    dist = 1.0 + torch.rand(n, k, generator=g)
    dist[:, 0] = 0.1
    x = values[holder]
    p_fm = torch.full((n, c), 1 / 21, dtype=torch.float64)
    dev = [{"x": x[i * 200:(i + 1) * 200], "p_fm": p_fm[i * 200:(i + 1) * 200],
            "c_fm": 1 - p_fm[i * 200:(i + 1) * 200], "q": torch.ones(c)} for i in range(2)]
    drawn = torch.randint(0, m, (n, k), generator=g).int()
    grp = kr.Group(dev, values, [0, 1], {"X": (idx.int(), dist), "X24": (idx.int(), dist)}, drawn, "cpu")
    rows0, rows1 = torch.arange(200), torch.arange(200, 400)
    scene_of = torch.repeat_interleave(torch.arange(2), 200)
    base = kr.scene_sums(grp, torch.arange(n), scene_of, 2, None, None)
    assert abs(base[1].item() - 200 * c * torch.log2(torch.tensor(21.0)).item()) < 1e-3
    fx = kr.fit_group(grp, rows0, "X", 300, 0.05)
    held = kr.scene_sums(grp, rows1, scene_of, 2, "X", fx)
    assert held[0].item() == 0.0 and held[1].item() < 0.5 * base[1].item()
    assert torch.sigmoid(fx["a"]).min().item() > 0.3 and fx["curve"][-1] < fx["curve"][0]
    fr = kr.fit_group(grp, rows0, "R", 300, 0.05)
    assert kr.scene_sums(grp, rows1, scene_of, 2, "R", fr)[1].item() > 0.9 * base[1].item()


def test_fcgs_knn_room_block_reads_the_note_s_cases(tmp_path):
    """E081's block: the held-out savings per form and the main symbols' (scaled to the part), X - R and X - X24
    paired by scene; the reading on X - R: >= 0.5 % and > 2 SE -> room; >= 0.1 % -> small (with X - X24's
    direction); otherwise none; nothing before 20 scenes."""
    from gsclab.analysis import fcgs_knn_room as ka

    def report(cut, scenes=20):
        out = {}
        for i in range(scenes):
            streams = {}
            for s in ka.STREAMS:
                noise = 0.0001 * (2 * (i % 2) - 1)                  # zero mean over an even count
                streams[s] = {"rows": 10, "part_rows": 1000, "fcgs_bits": 1000.01, "base_bits": 1000.0,
                              "held_out": {f: 1000.0 * (1 - cut.get(f, 0.0) - noise) for f in ka.FORMS},
                              "in_sample": {f: 1000.0 * (1 - cut.get(f, 0.0)) for f in ka.FORMS}}
            out[f"{i:012d}"] = {"fold": int(i >= scenes // 2), "gaussians": 1000, "streams": streams}
        memory = {s: {"entries": 100, "entries_small": 25, "key_bytes": 1e9, "value_bytes": 1e8} for s in ka.STREAMS}
        fits = {f"{s}/{f}/fold{k}/group0": {"alpha_mean": 0.01, "h_over_q_median": 1.0,
                                            **({"tau_over_dbar": 1.0, "dbar": 2.0, "effective_neighbours": 3.0}
                                               if f != "R" else {})}
                for s in ka.STREAMS for f in ka.FORMS for k in (0, 1)}
        return {"scenes": out, "memory": memory, "fits": fits}

    sm = ka.summary(report({"X": 0.008, "R": 0.002, "X24": 0.007}))
    assert abs(sm[("X", "main")]["mean"] - 0.8) < 1e-9 and abs(sm[("X-R", "main")]["mean"] - 0.6) < 1e-9
    assert abs(sm[("X-X24", "geo")]["mean"] - 0.1) < 1e-9
    assert ka.reading(sm)["case"] == "room"
    out = ka.reading(ka.summary(report({"X": 0.003, "R": 0.001, "X24": 0.001})))
    assert out["case"] == "small" and out["grows"]
    assert ka.reading(ka.summary(report({"X": 0.001, "R": 0.001, "X24": 0.001})))["case"] == "none"
    assert ka.reading(ka.summary(report({"X": 0.008}, scenes=10))) == {}
    text = ka.block(report({"X": 0.003, "R": 0.001, "X24": 0.001}))
    assert "| X − R（記憶そのもの） |" in text and "小さい" in text and "記憶を大きくすると増える" in text
    assert "まだない" in ka.block({})


def test_fcgs_self_memory_room_neighbours_come_from_the_earlier_stages():
    """E082's memory of a drawn row: S's k nearest rows (as a brute-force search finds them) and RS's draws come only
    from the rows of the stages before the row's (each row's symbols name the row); stage-0 rows, and rows whose
    earlier stages hold fewer than k rows, have no memory; the stages are Grids.group_of's."""
    import torch

    from gsclab.probes import fcgs_self_memory_room as sm

    g = torch.Generator().manual_seed(0)
    n, k = 600, sm.K
    cum = [0, 100, 200, 400, n]
    keys = torch.randn(n, 12, generator=g) * 3 + 5
    x = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 3)      # a row's symbols are its index
    idx = torch.randperm(n, generator=g)[:150]
    stage = sm.stages_of(idx, cum)
    ref = torch.bucketize(idx, torch.tensor(cum[1:4]), right=True)
    assert torch.equal(stage, ref) and set(stage.tolist()) == {0, 1, 2, 3}
    out = sm.self_neighbours(keys, x, idx, stage, cum, [0, 2], torch.Generator().manual_seed(1), "cpu")
    assert torch.equal(out["has"], stage > 0)
    for i in range(len(idx)):
        st = int(stage[i])
        if st == 0:
            assert out["S_v"][i].abs().sum() == 0 and out["RS_v"][i].abs().sum() == 0
            continue
        d = ((keys[: cum[st]].double() - keys[idx[i]].double()) ** 2).sum(1)
        ref_d, ref_i = torch.topk(d, k, largest=False)
        assert torch.allclose(out["S_d"][i].double(), ref_d, rtol=1e-4, atol=1e-3)
        assert torch.equal(out["S_v"][i][:, 0].long(), ref_i) and torch.equal(out["S_v"][i][:, 1].long(), ref_i)
        assert out["RS_v"][i].max() < cum[st] and out["RS_v"][i].min() >= 0
    few = sm.self_neighbours(keys, x, idx, stage, [0, 10, 200, 400, n], [0], torch.Generator().manual_seed(1), "cpu")
    assert not few["has"][stage == 1].any() and few["has"][stage == 2].all()


def test_fcgs_self_memory_room_fit_uses_a_memory_that_holds_the_symbol_and_keeps_stage_0_at_fm():
    """E082's fit on a toy memory: the nearest neighbour of each row with a memory holds its symbols (the other 15
    random, farther); FM gives every symbol 1/21; stage-0 rows keep FM's bits under any fit. Fitted on one scene,
    S saves most of the other scene's bits of the rows with a memory; RS (random symbols, equal weights) saves
    almost nothing; the stage sums add up to the scene's."""
    import math

    import torch

    from gsclab.probes import fcgs_self_memory_room as sm

    g = torch.Generator().manual_seed(0)
    n, c, k = 200, 2, sm.K
    dev = []
    for _ in range(2):
        x = torch.randint(-10, 11, (n, c), generator=g).float()
        stage = torch.randint(0, 4, (n,), generator=g).to(torch.int8)
        has = stage > 0
        s_v = torch.randint(-10, 11, (n, k, c), generator=g).float()
        s_v[:, 0] = x
        s_d = 1.0 + torch.rand(n, k, generator=g)
        s_d[:, 0] = 0.1
        s_v[~has], s_d[~has] = 0.0, 0.0
        rs_v = torch.randint(-10, 11, (n, k, c), generator=g).float()
        rs_v[~has] = 0.0
        p_fm = torch.full((n, c), 1 / 21, dtype=torch.float64)
        dev.append({"x": x, "p_fm": p_fm, "c_fm": 1 - p_fm, "q": torch.ones(c), "stage": stage,
                    "groups": {0: {"has": has, "S_d": s_d, "S_v": s_v, "RS_v": rs_v}}})
    rows0, rows1 = torch.arange(n), torch.arange(n, 2 * n)
    scene_of = torch.repeat_interleave(torch.arange(2), n)
    gs = sm.SelfGroup(dev, 0, [0, 1], "S", "cpu")
    base = sm.stage_sums(gs, torch.arange(2 * n), scene_of, 2, None, None)
    per_symbol = math.log2(21)
    assert abs(base[1].sum().item() - n * c * per_symbol) < 1e-3
    fs = sm.fit_group(gs, rows0, 300, 0.05)
    held = sm.stage_sums(gs, rows1, scene_of, 2, "S", fs)
    assert held[0].abs().sum().item() == 0.0
    zero = int((dev[1]["stage"] == 0).sum())
    assert abs(held[1, 0].item() - zero * c * per_symbol) < 1e-3                  # stage 0: FM's bits
    assert held[1, 1:].sum().item() < 0.5 * base[1, 1:].sum().item()
    assert torch.sigmoid(fs["a"]).min().item() > 0.3 and fs["curve"][-1] < fs["curve"][0]
    gr = sm.SelfGroup(dev, 0, [0, 1], "RS", "cpu")
    fr = sm.fit_group(gr, rows0, 300, 0.05)
    held_r = sm.stage_sums(gr, rows1, scene_of, 2, "RS", fr)
    assert held_r[1].sum().item() > 0.9 * base[1].sum().item()
    assert abs(held_r[1, 0].item() - zero * c * per_symbol) < 1e-3


def test_fcgs_self_memory_room_block_reads_the_note_s_cases():
    """E082's block: the held-out savings per form, S - RS paired by scene (reading 1: >= 0.5 % and > 2 SE -> room;
    >= 0.1 % -> small; otherwise none), RS's own saving (reading 2: >= 0.5 % and > 2 SE), S - X against E081's
    report on the same scenes, the savings by stage; nothing before 20 scenes."""
    from gsclab.analysis import fcgs_self_memory_room as sa

    def report(cut, scenes=20):
        out = {}
        for i in range(scenes):
            streams = {}
            for s in sa.STREAMS:
                noise = 0.0001 * (2 * (i % 2) - 1)
                held = {f: 1000.0 * (1 - cut.get(f, 0.0) - noise) for f in sa.FORMS}
                streams[s] = {"rows": 10, "part_rows": 1000, "cum": [0, 1, 2, 4, 6], "stage_rows": [2, 2, 3, 3],
                              "memory_rows": 8, "key_check": 1e-7, "fcgs_bits": 1000.01, "base_bits": 1000.0,
                              "base_by_stage": [200.0, 200.0, 300.0, 300.0],
                              "held_out": held,
                              "held_out_by_stage": {f: [200.0, 200.0 - (1000.0 - held[f]) / 4,
                                                        300.0 - 3 * (1000.0 - held[f]) / 8,
                                                        300.0 - 3 * (1000.0 - held[f]) / 8] for f in sa.FORMS},
                              "in_sample": {f: 1000.0 * (1 - cut.get(f, 0.0)) for f in sa.FORMS}}
            out[f"{i:012d}"] = {"fold": int(i >= scenes // 2), "gaussians": 1000, "streams": streams}
        fits = {f"{s}/{f}/fold{k}/group0": {"alpha_mean": 0.01, "h_over_q_median": 1.0,
                                            **({"tau_over_dbar": 1.0, "dbar": 2.0, "effective_neighbours": 3.0}
                                               if f == "S" else {})}
                for s in sa.STREAMS for f in sa.FORMS for k in (0, 1)}
        return {"scenes": out, "fits": fits, "pairing_with_e081": {"pairs": 60, "max_relative_difference": 0.0}}

    def e081(x_cut, scenes=20):
        return {"scenes": {f"{i:012d}": {"streams": {s: {"rows": 10, "part_rows": 1000, "base_bits": 1000.0,
                                                          "held_out": {"X": 1000.0 * (1 - x_cut)}}
                                                      for s in sa.STREAMS}} for i in range(scenes)}}

    sm = sa.summary(report({"S": 0.009, "RS": 0.002}), e081(0.001))
    assert abs(sm[("S", "main")]["mean"] - 0.9) < 1e-9 and abs(sm[("S-RS", "main")]["mean"] - 0.7) < 1e-9
    assert abs(sm[("S-X", "main")]["mean"] - 0.8) < 1e-9
    assert abs(sm[("stage", "S", 0)]["mean"]) < 1e-9 and sm[("stage", "S", 3)]["mean"] > sm[("S", "main")]["mean"]
    out = sa.reading(sm)
    assert out["case"] == "room" and not out["statistics"]
    out = sa.reading(sa.summary(report({"S": 0.009, "RS": 0.006})))
    assert out["case"] == "small" and out["statistics"]
    assert sa.reading(sa.summary(report({"S": 0.0005, "RS": 0.0}))) ["case"] == "none"
    assert sa.reading(sa.summary(report({"S": 0.009}, scenes=10))) == {}
    text = sa.block(report({"S": 0.009, "RS": 0.006}), e081(0.001))
    assert "| S − RS（鍵で選ぶこと） |" in text and "小さい" in text and "統計に、余地がある" in text
    assert "S − X" in text and "段3" in text
    assert "まだない" in sa.block({})


def test_fcgs_memory_locality_forms_match_a_brute_force_search():
    """E083's memories of a drawn row (each row's symbols name the row): C64 is the 64 nearest rows in 3D among the
    rows of the earlier stages; G its 16 nearest; SN the 16 of C64 nearest by the key; SF the 16 nearest by the key
    outside C64; S the 16 nearest by the key among all earlier rows (nearest first); rows of stage 0, or with fewer
    than 80 earlier rows, have no memory; `outside` keeps the key order and skips C64's rows."""
    import torch

    from gsclab.probes import fcgs_memory_locality as ml

    ki = torch.tensor([[5, 1, 7, 3, 9, 4]])
    oi, od = ml.outside(ki, torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]), torch.tensor([[1, 9]]), 3)
    assert oi.tolist() == [[5, 7, 3]] and torch.allclose(od, torch.tensor([[0.1, 0.3, 0.4]]))
    g = torch.Generator().manual_seed(0)
    n, k, near = 900, ml.K, ml.NEAR
    cum = [0, 150, 300, 600, n]
    pos = torch.rand(n, 3, generator=g)
    keys = torch.randn(n, 12, generator=g) * 3 + 5
    x = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 3)
    idx = torch.randperm(n, generator=g)[:120]
    stage = ml.stages_of(idx, cum)
    assert set(stage.tolist()) == {0, 1, 2, 3}
    nc = ml.near_candidates(pos, idx, stage, cum, "cpu")
    assert torch.equal(nc["has"], stage > 0)
    out = ml.local_neighbours(keys, x, idx, stage, cum, [0, 2], nc, "cpu")
    for i in range(len(idx)):
        st = int(stage[i])
        if st == 0:
            assert (out["G_i"][i] == -1).all() and out["SF_v"][i].abs().sum() == 0
            continue
        m = cum[st]
        d3 = ((pos[:m].double() - pos[idx[i]].double()) ** 2).sum(1)
        ref_near = torch.topk(d3, near, largest=False).indices
        assert torch.equal(nc["i"][i], ref_near)
        assert torch.allclose(nc["d"][i].double(), d3[ref_near], rtol=1e-4, atol=1e-6)
        assert torch.equal(out["G_i"][i], ref_near[:k]) and torch.equal(out["G_v"][i][:, 0].long(), ref_near[:k])
        dk = ((keys[:m].double() - keys[idx[i]].double()) ** 2).sum(1)
        sn_ref = ref_near[torch.topk(dk[ref_near], k, largest=False).indices]
        assert torch.equal(out["SN_i"][i], sn_ref) and torch.equal(out["SN_v"][i][:, 1].long(), sn_ref)
        masked = dk.clone()
        masked[ref_near] = float("inf")
        sf_ref = torch.topk(masked, k, largest=False).indices
        assert torch.equal(out["SF_i"][i], sf_ref) and not set(sf_ref.tolist()) & set(ref_near.tolist())
        s_ref = torch.topk(dk, k, largest=False).indices
        assert torch.equal(out["S_i"][i], s_ref)
        assert int(out["s_in_near"][i]) == len(set(s_ref.tolist()) & set(ref_near.tolist()))
        assert bool(out["s_first_in_near"][i]) == (int(s_ref[0]) in set(ref_near.tolist()))
    few = ml.near_candidates(pos, idx, stage, [0, 70, 300, 600, n], "cpu")
    assert not few["has"][stage == 1].any() and few["has"][stage == 2].all()
    dsc = ml.describe(out, x, idx, [0, 2], nc["has"], torch.zeros(len(idx), 2))
    assert dsc["rows"] == int((stage > 0).sum()) and dsc["matches"]["G"] == 0 and dsc["channels"] == 2


def test_fcgs_memory_locality_fits_read_each_form_from_the_cache(tmp_path):
    """E083's stage 2 on a toy cache of four scenes (two folds): every form is fitted as E082's S (theta fitted,
    weights from the form's distances); the form whose nearest neighbour holds the row's symbols (G here) saves most
    of the held-out bits of the rows with a memory, the others (random symbols) almost nothing; the base bits are FM's
    over all rows; the report keeps the counts and the checks."""
    import math

    import torch

    from gsclab.fcgs_dict import STREAMS, channel_groups
    from gsclab.probes import fcgs_memory_locality as ml

    g = torch.Generator().manual_seed(0)
    n, k = 60, ml.K
    sids = [f"{i:012d}" for i in range(4)]
    for sid in sids:
        for s in STREAMS:
            c_all = sum(len(cols) for cols in channel_groups(s))
            x = torch.randint(-10, 11, (n, c_all), generator=g).float()
            stage = torch.randint(0, 4, (n,), generator=g).to(torch.int8)
            has = stage > 0
            p_fm = torch.full((n, c_all), 1 / 21, dtype=torch.float64)
            torch.save({"gaussians": 1000, "part_rows": 600, "cum": [0, 100, 200, 400, 600], "x": x,
                        "q": torch.ones(c_all), "p_fm": p_fm, "c_fm": 1 - p_fm, "stage": stage, "has": has,
                        "describe": {j: {"rows": int(has.sum()), "channels": len(cols), "s_in_near": 3,
                                         "s_first_in_near": 1, "s_first_in_g": 1,
                                         "matches": {f: 0 for f in ("S", "G", "SN", "SF", "RS")}}
                                     for j, cols in enumerate(channel_groups(s))},
                        "s_check": 0.0, "s_value_rows": 0}, ml.file_of(tmp_path, sid, s))
            for j, cols in enumerate(channel_groups(s)):
                for f in ml.FORMS:
                    v = torch.randint(-10, 11, (n, k, len(cols)), generator=g).float()
                    d = 1.0 + torch.rand(n, k, generator=g)
                    if f == "G":
                        v[:, 0] = x[:, cols]
                        d[:, 0] = 0.1
                    v[~has], d[~has] = 0.0, 0.0
                    torch.save({"v": v, "d": d}, ml.form_file(tmp_path, sid, s, j, f))
    fits = ml.stage_fits(tmp_path, sids, 200, "cpu")
    rep = ml.report_of(fits, 200)
    per_symbol = math.log2(21)
    for sid in sids:
        st = rep["scenes"][sid]["streams"]["geo"]
        assert abs(st["base_bits"] - n * 8 * per_symbol) < 1e-3                       # float32 bits
        assert st["held_out"]["G"] < 0.5 * st["base_bits"]
        assert st["held_out"]["SN"] > 0.9 * st["base_bits"] and st["held_out"]["SF"] > 0.9 * st["base_bits"]
        assert abs(sum(st["held_out_by_stage"]["G"]) - st["held_out"]["G"]) < 1e-3
        assert st["describe"]["0"]["s_in_near"] == 3
    assert set(rep["fits"]) == {f"{s}/{f}/fold{kk}/group{j}" for s in STREAMS for f in ml.FORMS for kk in (0, 1)
                                for j in range(len(channel_groups(s)))}
    assert all("tau_over_dbar" in v for v in rep["fits"].values())
    assert (tmp_path / "fits_geo.json").exists()


def test_fcgs_memory_locality_block_reads_the_note_s_cases():
    """E083's block: the held-out savings of G, SN and SF with E082's S and RS on the same scenes; reading A on
    S - SN (< 0.1 % or not > 2 SE -> near; otherwise far), reading B on SN - G (>= 0.1 % and > 2 SE -> key; otherwise
    distance); the descriptive counts; nothing before 20 scenes or without E082's report."""
    from gsclab.analysis import fcgs_memory_locality as la

    def streams(cut, forms, extra):
        out = {}
        for s in la.STREAMS:
            held = {f: 1000.0 * (1 - cut.get(f, 0.0) - extra) for f in forms}
            out[s] = {"rows": 10, "part_rows": 1000, "cum": [0, 1, 2, 4, 6], "base_bits": 1000.0,
                      "base_by_stage": [200.0, 200.0, 300.0, 300.0], "held_out": held,
                      "held_out_by_stage": {f: [200.0, 200.0 - (1000.0 - held[f]) / 4,
                                                300.0 - 3 * (1000.0 - held[f]) / 8,
                                                300.0 - 3 * (1000.0 - held[f]) / 8] for f in forms},
                      "in_sample": {f: 1000.0 * (1 - cut.get(f, 0.0)) for f in forms},
                      "memory_rows": 8, "s_check": 1e-7, "s_value_rows": 0,
                      "describe": {"0": {"rows": 8, "channels": 2, "s_in_near": 64, "s_first_in_near": 6,
                                         "s_first_in_g": 4, "matches": {"S": 8, "G": 4, "SN": 6, "SF": 2, "RS": 1}}}}
        return out

    def reports(cut, scenes=20):
        e083 = {"scenes": {}, "fits": {}, "pairing_with_e082": {"pairs": 60, "max_relative_difference": 0.0}}
        e082 = {"scenes": {}}
        for i in range(scenes):
            noise = 0.0001 * (2 * (i % 2) - 1)
            e083["scenes"][f"{i:012d}"] = {"fold": int(i >= scenes // 2), "gaussians": 1000,
                                           "streams": streams(cut, la.FORMS, noise)}
            e082["scenes"][f"{i:012d}"] = {"streams": streams(cut, ("S", "RS"), 0.0)}
        e083["fits"] = {f"{s}/{f}/fold{k}/group0": {"alpha_mean": 0.01, "h_over_q_median": 1.0, "tau_over_dbar": 1.0,
                                                    "dbar": 2.0, "effective_neighbours": 3.0}
                        for s in la.STREAMS for f in la.FORMS for k in (0, 1)}
        return e083, e082

    r, e = reports({"S": 0.006, "RS": 0.0002, "G": 0.0058, "SN": 0.0059, "SF": 0.001})
    sm = la.summary(r, e)
    assert abs(sm[("S", "main")]["mean"] - 0.6) < 1e-9 and abs(sm[("S-SN", "main")]["mean"] - 0.01) < 1e-6
    out = la.reading(sm)
    assert out["A"] == "near" and out["B"] == "distance"
    out = la.reading(la.summary(*reports({"S": 0.006, "RS": 0.0, "G": 0.002, "SN": 0.004, "SF": 0.004})))
    assert out["A"] == "far" and out["B"] == "key"
    assert la.reading(la.summary(*reports({"S": 0.006}, scenes=10))) == {}
    text = la.block(*reports({"S": 0.006, "RS": 0.0, "G": 0.002, "SN": 0.004, "SF": 0.004}))
    assert "| S − SN（近い候補に限ると失うもの、読み方A） |" in text and "離れた行が足す" in text
    assert "鍵で選ぶことが効く" in text and "段3" in text and "C64に入る数の平均 8.00" in text
    assert "まだない" in la.block({}, {})


def test_fcgs_memory_candidates_are_the_nearest_earlier_rows_and_the_draws_stay_earlier():
    """gsclab.fcgs_memory.Positions: for a coded row of stage g >= 1, `near` gives the k nearest rows in 3D among the
    rows of stages 0 .. g-1 (a brute force agrees), nearest first, with the stage gaps; `random` draws only among
    those rows (the same draws from the same generator); stage-0 rows, and rows with fewer than k earlier rows, have
    none; the training buffer's features equal the evaluation's."""
    import numpy as np
    import torch

    from gsclab.fcgs_memory import Positions, candidate_features
    from gsclab.fcgs_memory_train import candidate_rows, feats_of, gather, rows_of

    g = torch.Generator().manual_seed(0)
    n, k = 700, 16
    cum = [0, 100, 250, 450, n]
    xyz = torch.rand(n, 3, generator=g)
    pos = Positions(xyz, cum)
    rows = torch.randperm(n, generator=g)[:150].numpy()
    near = pos.near(rows, k)
    st = np.searchsorted(np.asarray(cum[1:4]), rows, side="right")
    assert np.array_equal(near["stage"], st) and np.array_equal(near["valid"], st > 0)
    x = xyz.double().numpy()
    for t in range(len(rows)):
        if st[t] == 0:
            assert (near["i"][t] == -1).all()
            continue
        d = ((x[: cum[st[t]]] - x[rows[t]]) ** 2).sum(1)
        ref = np.argsort(d, kind="stable")[:k]
        assert np.array_equal(near["i"][t], ref) and np.allclose(near["d2"][t], d[ref])
        cand_stage = np.searchsorted(np.asarray(cum[1:4]), near["i"][t], side="right")
        assert np.array_equal(near["gap"][t], st[t] - cand_stage)
    draws = pos.random(rows, np.random.default_rng(5), k)
    again = pos.random(rows, np.random.default_rng(5), k)
    assert np.array_equal(draws["i"], again["i"])
    for t in range(len(rows)):
        if st[t] > 0:
            assert draws["i"][t].max() < cum[st[t]] and draws["i"][t].min() >= 0
    few = pos.near(rows, 120)
    assert not few["valid"][st == 1].any() and few["valid"][st == 2].all()
    q = torch.tensor([0.5, 0.25, 1.0])
    steps = torch.randint(-40, 40, (n, 3), generator=g)
    ref = candidate_features(steps.float() * q, q, near, pos.offsets(rows, near), "cpu")
    buffered = {"ctx": torch.zeros(len(rows), 2), "hyper": torch.zeros(len(rows), 2), "x": torch.zeros(len(rows), 3),
                "q": q, "idx": torch.from_numpy(rows), "symbols": steps.to(torch.int16), "xyz": xyz.float(),
                "cand": torch.from_numpy(near["i"].astype(np.int32)), "d2": torch.from_numpy(near["d2"].astype(np.float32)),
                "valid": torch.from_numpy(near["valid"]), "stage": torch.from_numpy(near["stage"].astype(np.int8)),
                "gap": torch.from_numpy(near["gap"].astype(np.int8))}
    got = gather(buffered, torch.arange(len(rows)))
    got["q"] = q
    f = feats_of(got, slice(0, len(rows)))
    # rows without memory read 0 on both sides (the decoder may not have decoded the clamped index's row yet)
    none = ~ref["valid"]
    assert none.any() and (ref["values"][none] == 0).all() and (f["values"][none] == 0).all()
    for key in ("values", "offsets", "logd", "log_d2_1"):
        assert torch.allclose(f[key], ref[key], atol=1e-5), key
    for key in ("gap", "valid", "stage"):
        assert torch.equal(f[key].long(), ref[key].long()), key
    # the buffer keeps only the rows that can be candidates (stages 0-2): the same features
    assert candidate_rows(cum) == cum[3] and candidate_rows([0, 0, 0, 0, 1]) == 1
    assert int(near["i"].max()) < cum[3] and int(draws["i"].max()) < cum[3]
    trimmed = gather({**buffered, "symbols": steps[: candidate_rows(cum)].to(torch.int16)}, torch.arange(len(rows)))
    trimmed["q"] = q
    ft = feats_of(trimmed, slice(0, len(rows)))
    assert all(torch.equal(ft[key], f[key]) for key in f)
    # a piece moved to a device by rows_of / feats_of is the same piece
    piece = slice(10, 70)
    moved = feats_of(got, piece, "cpu")
    assert all(torch.equal(moved[key], feats_of(got, piece)[key]) for key in moved)
    got.update(ctx=torch.randn(len(rows), 5, generator=g), hyper=torch.randn(len(rows), 2, generator=g),
               x=torch.randn(len(rows), 3, generator=g))
    r = rows_of(got, piece, "cpu")
    assert torch.equal(r["ctx"], got["ctx"][10:70]) and r["q"].shape == (60, 3) and torch.equal(r["q"][7], q)


def test_fcgs_memory_head_starts_at_fm_and_a_copying_memory_saves_bits():
    """gsclab.fcgs_memory: extra_with_y returns E069's Extra.forward exactly; group_bits without a memory is
    fcgs_entropy.mixture_bits, and with the head's starting logit (-8) or a masked row (-1e9) it stays at (or next
    to) FM's bits; a memory whose candidates hold the row's symbol, given weight, saves bits; the memory head and its
    control (mlp) have about the same number of parameters; the coder's lists carry the same weights as group_bits."""
    import numpy as np
    import torch

    from gsclab.fcgs_dict import SIZES, Extra
    from gsclab.fcgs_entropy import mixture_bits
    from gsclab.fcgs_memory import MemoryHead, Positions, candidate_features, extra_with_y, group_bits
    from gsclab.fcgs_memory_train import mixture_lists

    g = torch.Generator().manual_seed(0)
    e = Extra("feq", "mlp").eval()
    ctx_dim, hyp, c_all = SIZES["feq"]
    n = 64
    r = {"ctx": torch.randn(n, ctx_dim, generator=g), "hyper": torch.randn(n, hyp, generator=g),
         "x": torch.randn(n, c_all, generator=g)}
    with torch.no_grad():
        ref = e(r)
        got, ys = extra_with_y(e, r)
    assert all(torch.equal(a, b) for a, b in zip(ref, got)) and len(ys) == 3 and ys[0].shape == (n, 512)
    for s in ("fea", "feq", "geo"):
        a = sum(p.numel() for p in MemoryHead(s, "memory").parameters())
        b = sum(p.numel() for p in MemoryHead(s, "mlp").parameters())
        assert abs(b - a) / a < 0.01
    c = 8
    q = torch.full((n, c), 0.1)
    x = torch.randint(-20, 20, (n, c), generator=g).float() * 0.1
    base = [(torch.randn(n, c, generator=g), torch.rand(n, c, generator=g) + 0.2, torch.randn(n, c, generator=g))
            for _ in range(2)]
    fm = mixture_bits(x, [b[0] for b in base], [b[1] for b in base], [b[2] for b in base], q)
    assert torch.equal(group_bits(x, q, base, None), fm)
    m = 16
    copy = x[:, None, :].expand(n, m, c).clone()
    logw = torch.log_softmax(torch.zeros(n, m), -1)
    masked = (copy, torch.full((n, c), 0.01), torch.full((n, c), -1e9), logw)
    assert torch.allclose(group_bits(x, q, base, masked), fm, atol=1e-6)
    start = (copy, torch.full((n, c), 0.05), torch.full((n, c), -8.0), logw)
    assert (group_bits(x, q, base, start) <= fm + 1e-4).all()
    strong = (copy, torch.full((n, c), 0.05), torch.full((n, c), 3.0), logw)
    assert group_bits(x, q, base, strong).sum() < 0.5 * fm.sum()
    means, scales, probs = mixture_lists(base, strong)
    assert len(means) == len(scales) == len(probs) == 2 + m
    assert torch.allclose(torch.stack(probs, -1).sum(-1), torch.ones(n * c), atol=1e-5)
    xyz = torch.rand(300, 3, generator=g)
    pos = Positions(xyz, [0, 50, 100, 200, 300])
    rows = np.arange(300)
    near = pos.near(rows, 64)
    sym = torch.randint(-5, 5, (300, 8), generator=g).float() * 0.1
    feats = candidate_features(sym, torch.full((8,), 0.1), near, pos.offsets(rows, near), "cpu")
    head = MemoryHead("geo", "memory")
    out = head([torch.randn(300, 512, generator=g)], feats, torch.full((8,), 0.1))[0]
    assert out[0].shape == (300, 16, 8) and out[3].shape == (300, 16)
    assert torch.allclose(out[3].exp().sum(-1), torch.ones(300), atol=1e-5)
    assert (out[2][~torch.as_tensor(near["valid"])] == -1e9).all() and (out[2][torch.as_tensor(near["valid"])] == -8.0).all()


def test_fcgs_memory_content_form_reads_each_group_s_projection():
    """E084's MC: the fixed projection is orthonormal and the same every time; candidate_features gathers the
    candidates' projected representations [n, k, groups, 64]; the head's keys differ by group only through them;
    the buffer's fp16 content reaches the head as the store holds it."""
    import numpy as np
    import torch

    from gsclab.fcgs_memory import CONTENT, MemoryHead, Positions, candidate_features, content_projection
    from gsclab.fcgs_memory_train import feats_of, gather

    p1, p2 = content_projection("feq", 2), content_projection("feq", 2)
    assert torch.equal(p1, p2) and torch.allclose(p1.T @ p1, torch.eye(CONTENT), atol=1e-5)
    assert not torch.equal(p1, content_projection("feq", 1))
    g = torch.Generator().manual_seed(0)
    n = 300
    xyz = torch.rand(n, 3, generator=g)
    pos = Positions(xyz, [0, 50, 100, 200, n])
    rows = np.arange(n)
    near = pos.near(rows, 64)
    store = torch.randn(n, 3, CONTENT, generator=g).half()
    sym = torch.randint(-5, 5, (n, 48), generator=g).float()
    feats = candidate_features(sym, torch.ones(48), near, pos.offsets(rows, near), "cpu", store)
    i = np.where(near["i"] >= 0, near["i"], 0)
    v = torch.as_tensor(near["valid"])
    assert torch.equal(feats["content"][v], store[torch.as_tensor(i)].float()[v])
    assert (~v).any() and (feats["content"][~v] == 0).all()          # rows without memory read 0
    head = MemoryHead("feq", "memory", content=True)
    k0, k1 = head.keys(feats, 0), head.keys(feats, 1)
    assert k0.shape == (n, 64, head.heads, head.key_dim) and not torch.allclose(k0, k1)
    same = dict(feats, content=feats["content"][:, :, :1].expand(-1, -1, 3, -1))
    assert torch.allclose(head.keys(same, 0), head.keys(same, 2))
    buffered = {"ctx": torch.zeros(n, 2), "hyper": torch.zeros(n, 2), "x": torch.zeros(n, 48), "q": torch.ones(48),
                "idx": torch.from_numpy(rows), "symbols": sym.to(torch.int16), "xyz": xyz.float(),
                "cand": torch.from_numpy(near["i"].astype(np.int32)), "d2": torch.from_numpy(near["d2"].astype(np.float32)),
                "valid": torch.from_numpy(near["valid"]), "stage": torch.from_numpy(near["stage"].astype(np.int8)),
                "gap": torch.from_numpy(near["gap"].astype(np.int8)), "content": store}
    got = gather(buffered, torch.arange(n))
    got["q"] = torch.ones(48)
    assert torch.equal(feats_of(got, slice(0, n))["content"], feats["content"])
    # the stored value: sign(v) log(1 + |v|) in fp16, finite where v is beyond fp16's range (FM's geo y was)
    from gsclab.fcgs_memory import content_value
    v = torch.tensor([[-1.0e6, -2.0, 0.0, 0.5, 7.0e4, 3.0e38]])
    cv = content_value(v)
    assert cv.dtype == torch.float16 and torch.isfinite(cv).all()
    assert torch.allclose(cv.float(), torch.sign(v) * torch.log1p(v.abs()), rtol=1e-3)


def test_fcgs_memory_distance_features_are_bounded_and_registered_where_regular():
    """E084's scale-free features (the 2026-12-15 amendment before any recorded run): where the nearest candidate is
    at least RATIO x the farthest's distance they are the registered ones (offsets in units of the nearest distance,
    log d2 / d2_nearest); a row whose position repeats an earlier row's (d2 = 0) gets bounded, finite features; the
    reference is the nearest candidate even when the candidates are not sorted (the R form's draws)."""
    import math

    import torch

    from gsclab.fcgs_memory import EPS, RATIO, distance_features

    g = torch.Generator().manual_seed(3)
    n, k = 50, 16
    diff = torch.randn(n, k, 3, generator=g)
    d2 = (diff ** 2).sum(-1)
    d2, order = d2.sort(1)
    diff = torch.gather(diff, 1, order[..., None].expand(n, k, 3))
    valid = torch.ones(n, dtype=torch.bool)
    regular = d2[:, 0] >= RATIO ** 2 * d2[:, -1]
    f = distance_features(d2, diff, valid)
    ref = d2[:, :1]
    assert regular.sum() > 40
    assert torch.allclose(f["offsets"][regular], (diff / ref.sqrt()[..., None])[regular], rtol=1e-5, atol=1e-6)
    assert torch.allclose(f["logd"][regular], torch.log(d2 / ref)[regular], rtol=1e-5, atol=1e-6)
    assert torch.allclose(f["log_d2_1"], torch.log(d2[:, 0] + EPS))
    # a repeated position (the nearest candidate at distance 0) and a near-repeat: bounded
    d2r, diffr = d2.clone(), diff.clone()
    d2r[:5, 0], diffr[:5, 0] = 0.0, 0.0
    d2r[5:10, 0], diffr[5:10, 0] = 1e-14, 1e-7
    fr = distance_features(d2r, diffr, valid)
    for key in ("offsets", "logd", "log_d2_1"):
        assert torch.isfinite(fr[key]).all(), key
    assert fr["offsets"].abs().max() <= 1 / RATIO * (1 + 1e-5) and fr["logd"].min() >= 0
    assert fr["logd"].max() <= 2 * math.log(1 / RATIO) + 1e-5
    # unsorted candidates (R): the same features as sorted, permuted alike
    perm = torch.randperm(k, generator=g)
    fu = distance_features(d2[:, perm], diff[:, perm], valid)
    assert torch.allclose(fu["offsets"], f["offsets"][:, perm], atol=1e-6)
    assert torch.allclose(fu["logd"], f["logd"][:, perm], atol=1e-6)
    # rows without memory (d2 = 0 everywhere, invalid): zeros
    f0 = distance_features(torch.zeros(2, k), torch.zeros(2, k, 3), torch.zeros(2, dtype=torch.bool))
    assert torch.equal(f0["offsets"], torch.zeros(2, k, 3)) and torch.equal(f0["logd"], torch.zeros(2, k))


def test_fcgs_memory_form_budget_and_phase1_rules(tmp_path):
    """E084's analysis: the budget check (M seed 0 at 40,000 steps >= 0.1 % fewer dev bits -> 40,000); phase 1's rule
    (the form F = MC if MC vs M >= 0.2 % and > 2 SE, else M; phase 2 if F vs L >= 0.2 % and > 2 SE), the savings per
    scene averaged over the seeds; nothing until every run is in."""
    import json

    from gsclab.analysis import fcgs_memory_form as mf

    def write(name, cut, seed=0, scenes=20):
        dev = {}
        for i in range(scenes):
            noise = 0.0002 * (2 * ((i + seed) % 2) - 1)
            dev[f"{i:012d}"] = {s: {"ideal": 1000.0 * (1 - cut - noise), "fm": 1000.0, "rows": 10} for s in mf.STREAMS}
        folder = tmp_path / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "results.json").write_text(json.dumps({"fcgs": {"dev": dev, "train_seconds": 100,
                                                                    "head_parameters": {"fea": 1, "feq": 1, "geo": 1}}}))

    write("M_seed0", 0.010)
    assert mf.budget(tmp_path) is None and "揃っていない" in mf.block(tmp_path)
    write("M_seed0_40k", 0.0105)
    assert mf.budget(tmp_path) == 20000
    write("M_seed0_40k", 0.0125)
    assert mf.budget(tmp_path) == 40000
    write("M_seed0_40k", 0.0105)
    for arm, cut in (("MC", 0.011), ("R", 0.002), ("L", 0.001)):
        write(f"{arm}_seed0", cut)
    assert mf.reading(mf.runs(tmp_path)) == {}
    for arm, cut in (("M", 0.010), ("MC", 0.011), ("R", 0.002), ("L", 0.001)):
        write(f"{arm}_seed1", cut, seed=1)
    out = mf.reading(mf.runs(tmp_path))
    assert out["form"] == "M" and out["phase2"] and abs(out["f_l"]["mean"] - 0.9 * 100 / 99.9) < 0.05
    for seed in (0, 1):
        write(f"MC_seed{seed}", 0.014, seed=seed)
    out = mf.reading(mf.runs(tmp_path))
    assert out["form"] == "MC" and out["phase2"]
    for seed in (0, 1):
        write(f"L_seed{seed}", 0.0135, seed=seed)
    out = mf.reading(mf.runs(tmp_path))
    assert out["form"] == "MC" and not out["phase2"]
    text = mf.block(tmp_path)
    assert "20,000回で読む" in text and "第2段は回さない" in text and "| M vs L |" in text


def test_fcgs_memory_buffer_threads_start_hand_over_and_stop(monkeypatch):
    """E084's MemoryBuffer (gsclab.fcgs_memory_train): the reader thread starts with the buffer and hands over parts
    of the listed scenes; the batcher draws rows over the buffered parts; close() stops both threads and lets the parts
    go; no thread raises (the trial of 2026-12-15 20:01 stopped because the reader read the stop flag before
    __init__ had made it)."""
    import threading
    from pathlib import Path

    import torch

    from gsclab import fcgs_memory_train as mt
    from gsclab.fcgs_dict import STREAMS

    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: errors.append(args))
    calls = []

    def fake_parts_of(ply, device="cpu"):
        calls.append(ply)
        return torch.zeros(10, 3), torch.zeros(10, 56), 3

    monkeypatch.setattr(mt, "parts_of", fake_parts_of)
    scenes = [Path("a.ply"), Path("b.ply")]
    buf = mt.MemoryBuffer(scenes, size=2, seed=0, keep=0.5, arm="L", k=4)
    ply, xyz, fea, part = buf.loaded.get(timeout=30)
    assert ply in scenes and xyz.shape == (10, 3) and fea.shape == (10, 56) and 0 <= part < 3 and calls
    g = torch.Generator().manual_seed(0)
    for n in (6, 10):
        buf.parts.append({"gaussians": n, **{s: {"ctx": torch.randn(n, 4, generator=g),
                                                  "hyper": torch.randn(n, 2, generator=g),
                                                  "x": torch.randn(n, 3, generator=g), "q": torch.ones(3)}
                                             for s in STREAMS}})
    buf.start(8, torch.Generator().manual_seed(1))
    rows, gaussians = buf.batches.get(timeout=30)
    assert gaussians == 8 and set(rows) == set(STREAMS)
    for s in STREAMS:
        assert rows[s]["ctx"].shape[1] == 4 and rows[s]["x"].shape[0] == 8 and torch.equal(rows[s]["q"], torch.ones(3))
    buf.close()
    assert not buf.reader.is_alive() and not buf.batcher.is_alive() and buf.parts == []
    assert not errors, [str(e.exc_value) for e in errors]
    # a thread that fails stops the buffer and its exception reaches the main thread (no wait for ever)

    def broken_parts_of(ply, device="cpu"):
        raise OSError("unreadable scene")

    monkeypatch.setattr(mt, "parts_of", broken_parts_of)
    bad = mt.MemoryBuffer(scenes, size=2, seed=0, keep=0.5, arm="L", k=4)
    try:
        bad.refresh(None, {})
        raise AssertionError("refresh returned")
    except RuntimeError as e:
        assert isinstance(e.__cause__, OSError) and bad.stopped.is_set()
    bad.close()
    assert not bad.reader.is_alive()


def test_fcgs_memory_group_slices_pick_the_group_columns():
    """E084's channel groups as slices (a view: indexing by a list copies it to the GPU and waits): the same columns
    as gsclab.fcgs_dict.channel_groups for every stream (fea 64 in a row, feq every third, geo all), and the same
    elements, written or read."""
    import pytest
    import torch

    from gsclab.fcgs_dict import STREAMS, channel_groups
    from gsclab.fcgs_memory import as_slice, group_slices

    g = torch.Generator().manual_seed(0)
    for s in STREAMS:
        groups, slices = channel_groups(s), group_slices(s)
        assert len(groups) == len(slices)
        width = max(c for cols in groups for c in cols) + 1
        t = torch.randn(7, width, generator=g)
        for cols, sl in zip(groups, slices):
            assert list(range(width))[sl] == cols
            assert torch.equal(t[:, sl], t[:, cols])
            a, b = torch.zeros_like(t), torch.zeros_like(t)
            a[:, sl], b[:, cols] = t[:, cols], t[:, cols]
            assert torch.equal(a, b)
    with pytest.raises(ValueError):
        as_slice([0, 1, 3])


def test_fcgs_memory_head_passes_without_gradients_give_the_same_outputs():
    """E084's head without gradients (the evaluation, the decoder) takes the rows in passes of EVAL_ROWS: the same
    outputs as one pass, for the memory form (with and without content) and the MLP form."""
    import numpy as np
    import torch

    from gsclab import fcgs_memory as fm
    from gsclab.fcgs_memory import CONTENT, MemoryHead, Positions, candidate_features

    g = torch.Generator().manual_seed(1)
    n = 1300
    assert n > fm.EVAL_ROWS
    xyz = torch.rand(n, 3, generator=g)
    pos = Positions(xyz, [0, 200, 400, 800, n])
    rows = np.arange(n)
    near = pos.near(rows, 64)
    sym = torch.randint(-5, 5, (n, 48), generator=g).float()
    store = torch.randn(n, 3, CONTENT, generator=g).half()
    feats = candidate_features(sym, torch.ones(48), near, pos.offsets(rows, near), "cpu", store)
    ys = [torch.randn(n, 512, generator=g) for _ in range(3)]
    q = torch.ones(48)
    for form, content in (("memory", False), ("memory", True), ("mlp", False)):
        head = MemoryHead("feq", form, content=content, seed=5)
        for prm in head.parameters():                 # leave the zero start: the outputs then depend on the inputs
            torch.nn.init.normal_(prm, std=0.05, generator=g)
        f = feats if form == "memory" else None
        one = head(ys, f, q)                          # gradients on: one pass
        with torch.no_grad():
            passes = head(ys, f, q)
            # the features made pass by pass (the decode check's form): the same outputs as the whole piece's
            lazy = None if f is None else (lambda a, b: {k: v[a:b] for k, v in f.items()})
            made = head(ys, lazy, q)
        for a, b, c in zip(one, passes, made):
            for x, y, z in zip(a, b, c):
                assert x.shape == y.shape and torch.allclose(x.detach(), y, rtol=1e-5, atol=1e-5), (form, content)
                assert torch.equal(y, z), (form, content)
    import pytest
    with pytest.raises(ValueError):
        MemoryHead("feq", "memory", seed=5)(ys, lambda a, b: feats, q)


def test_fcgs_memory_curves_find_each_stream_s_start(tmp_path):
    """E084's descriptive curves (2026-12-16): the start is the first step from which 5 records average >= 0.5 %;
    a step the run has not reached is empty; dev points are listed."""
    from gsclab.analysis import fcgs_memory_curves as fc
    run = tmp_path / "M_seed0"
    run.mkdir()
    rows = [{"iteration": it, "saving_fea": 5.0, "saving_feq": 0.0 if it < 1500 else 1.0, "saving_geo": 0.4}
            for it in range(100, 3001, 100)]
    rows.append({"iteration": 2000, "test_dev_saving": 1.5})
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    train, dev = fc.records(run)
    assert len(train) == 30 and len(dev) == 1
    assert fc.start_step(train, "fea") == 100
    assert fc.start_step(train, "feq") == 1300          # 1300..1700: 0, 0, 1, 1, 1 -> 0.6
    assert fc.start_step(train, "geo") is None
    assert fc.at(train, "feq", 1000) == 0.0 and fc.at(train, "feq", 2000) == 1.0
    assert fc.at(train, "fea", 5000) is None
    text = fc.table(tmp_path)
    assert "| M_seed0 | feq | 1,300 | 0.00% | 0.00% | 1.00% |" in text and "2,000回で1.500%" in text


def test_fcgs_memory_eval_keeps_one_stream_on_the_device_and_resumes_a_finished_training(tmp_path):
    """E084's evaluation (2026-12-16): `parked` keeps only the shared tensors of `prepare`'s part where they were,
    `stream_view` brings back exactly the tensors the stream reads (its symbols, steps and hyperprior symbols, and
    the values its grids are built from), with the same values; `finished` gives a run's checkpoint when its config
    is the run's (but the final evaluation's switch), refuses another config, and `last_seconds` reads the
    training's seconds from the curve."""
    import json

    import pytest
    import torch

    from gsclab.fcgs_dict import _stream_tensors
    from gsclab.fcgs_memory_train import (SHARED_KEYS, STREAM_KEYS, finished, last_seconds, parked,
                                          stream_view)

    g = torch.Generator().manual_seed(0)
    n, n_fea = 50, 30
    keys = ["norm_xyz", "freq", "mask_fea", "mask_feq", "lat_q", "fe_q", "geo_q", "fe_final", "q_fe", "q_geo",
            "lat_hyp_q", "fe_hyp_q", "geo_hyp_q", "xyz_sorted"]
    p = {k: torch.rand(n, 4, generator=g) for k in keys}
    p.update(n=n, sn=[0, 5, 15, 30, n], kn=[0, 3, 9, 18, n_fea], tn=[0, 2, 6, 12, n - n_fea], determ=True)
    whole = parked(p)
    assert whole is not p and all(whole[k] is p[k] for k in SHARED_KEYS)
    assert all(whole[k] == p[k] for k in ("n", "sn", "kn", "tn", "determ"))
    assert all(torch.equal(whole[k], p[k]) for k in keys)
    built_from = {"fea": "lat_q", "feq": "fe_final", "geo": "geo_q"}     # Grids.build's values per stream
    for s in ("fea", "feq", "geo"):
        view = stream_view(whole, s, device="cpu")
        assert view is not whole and set(view) == set(whole)
        assert built_from[s] in STREAM_KEYS[s]
        for t in _stream_tensors(view, s):
            assert t is None or any(t is view[k] for k in STREAM_KEYS[s])
        assert all(torch.equal(view[k], p[k]) for k in keys)
    assert not set(SHARED_KEYS) & {k for ks in STREAM_KEYS.values() for k in ks}

    cfg = {"arm": "M", "seed": 0, "steps": 20000, "lr": 1e-4, "final_eval": True, "data.model_path": str(tmp_path)}
    assert finished(tmp_path, cfg, device="cpu") is None
    heads = {"fea": {"w": torch.ones(2)}}
    torch.save({"heads": heads, "cfg": dict(cfg, final_eval=False)}, tmp_path / "checkpoint.pt")
    state = finished(tmp_path, cfg, device="cpu")
    assert torch.equal(state["heads"]["fea"]["w"], torch.ones(2)) and "train_seconds" not in state
    with pytest.raises(ValueError, match="steps"):
        finished(tmp_path, dict(cfg, steps=40000), device="cpu")
    with pytest.raises(ValueError, match="extra"):
        finished(tmp_path, dict(cfg, extra=1), device="cpu")
    records = [{"iteration": 100, "seconds": 130, "bits_per_gaussian": 90.0},
               {"iteration": 200, "seconds": 261, "bits_per_gaussian": 89.0},
               {"iteration": 200, "test_dev_bits": 1.0, "test_dev_fm_bits": 2.0, "test_dev_saving": 50.0}]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    assert last_seconds(tmp_path) == 261


def test_fcgs_scene_memory_candidates_merge_the_part_s_rows_and_the_bank():
    """E085's candidates (gsclab.fcgs_scene_memory.scene_near): for a row of part k, the k nearest in 3D of the
    part's earlier-stage rows (E084's) and the bank's rows (the earlier parts' rows in the part's frame), a brute
    force agrees; stage-0 rows read the bank only; without a bank (or one under k rows) the candidates are E084's;
    the features read the part's symbols or the bank's steps x q, E084's M head reads a bank candidate as gap 3; the
    training store (kept_part_scene's layout, gather_scene) gives the evaluation's features."""
    import numpy as np
    import torch

    from gsclab.fcgs_memory import Positions, candidate_features
    from gsclab.fcgs_memory_train import feats_of
    from gsclab.fcgs_scene_memory import (BANK_GAP, BankView, gather_scene, scene_features, scene_near,
                                          scene_offsets)

    g = torch.Generator().manual_seed(3)
    n, k, nb = 700, 16, 300
    cum = [0, 100, 250, 450, n]
    xyz = torch.rand(n, 3, generator=g)
    pos = Positions(xyz, cum)
    q = torch.tensor([0.5, 0.25, 1.0])
    steps = torch.randint(-40, 40, (n, 3), generator=g)
    bank_xyz = torch.rand(nb, 3, generator=g).double().numpy()
    bank_steps = torch.randint(-40, 40, (nb, 3), generator=g).to(torch.int16)
    view = BankView(bank_xyz, bank_steps, workers=1)
    rows = torch.randperm(n, generator=g)[:200].numpy()
    found = scene_near(pos, rows, k, view)
    st = np.searchsorted(np.asarray(cum[1:4]), rows, side="right")
    assert found["valid"].all() and np.array_equal(found["stage"], st) and (st == 0).any()
    x = xyz.double().numpy()
    for t in range(len(rows)):
        own = np.arange(cum[st[t]])
        d_own = ((x[own] - x[rows[t]]) ** 2).sum(1)
        d_bank = ((bank_xyz - x[rows[t]]) ** 2).sum(1)
        d = np.concatenate([d_own, d_bank])
        ref = np.argsort(d, kind="stable")[:k]
        is_bank = ref >= len(own)
        assert np.array_equal(found["bank"][t], is_bank)
        assert np.array_equal(found["i"][t], np.where(is_bank, ref - len(own), ref))
        assert np.allclose(found["d2"][t], d[ref])
        cand_stage = np.searchsorted(np.asarray(cum[1:4]), found["i"][t], side="right")
        assert np.array_equal(found["gap"][t], np.where(is_bank, BANK_GAP + 1, st[t] - cand_stage))
    assert found["bank"][st == 0].all() and found["bank"].any() and not found["bank"].all()
    for none in (None, BankView(bank_xyz[: k - 1], bank_steps[: k - 1], workers=1)):
        e084 = scene_near(pos, rows, k, none)
        ref = pos.near(rows, k)
        assert not e084["bank"].any() and all(np.array_equal(e084[key], ref[key]) for key in ref)
    offsets = scene_offsets(pos, rows, found, view)
    i = found["i"]
    cand = np.where(found["bank"][..., None], bank_xyz[np.where(found["bank"], i, 0)], x[np.where(found["bank"], 0, i)])
    assert np.allclose(offsets, cand - x[rows][:, None, :])
    feats = scene_features(steps.float() * q, q, found, offsets, "cpu", view)
    want = torch.where(torch.as_tensor(found["bank"])[..., None], bank_steps[torch.as_tensor(np.where(found["bank"], i, 0))].float(),
                       steps[torch.as_tensor(np.where(found["bank"], 0, i))].float()) * q
    assert torch.equal(feats["values"], want) and torch.equal(feats["steps"], want / q)
    assert int(feats["gap"].max()) == BANK_GAP and int(feats["gap"].min()) == 0
    m = scene_features(steps.float() * q, q, found, offsets, "cpu", view, m_gaps=True)
    assert torch.equal(m["gap"], feats["gap"].clamp_max(2)) and torch.equal(m["values"], feats["values"])
    # without the bank, the features are E084's candidate_features
    e084 = scene_near(pos, rows, k, None)
    a = scene_features(steps.float() * q, q, e084, scene_offsets(pos, rows, e084, None), "cpu", None)
    b = candidate_features(steps.float() * q, q, e084, pos.offsets(rows, e084), "cpu")
    assert all(torch.equal(a[key], b[key]) for key in b)
    # the training store: the part's rows of stages 0-2, then the bank rows some kept row reads
    cand_rows = cum[3]
    store_i = found["i"].copy()
    uniq, inv = np.unique(found["i"][found["bank"]], return_inverse=True)
    store_i[found["bank"]] = cand_rows + inv
    store = {"ctx": torch.zeros(len(rows), 2), "hyper": torch.zeros(len(rows), 2), "x": torch.zeros(len(rows), 3),
             "q": q, "symbols": torch.cat([steps[:cand_rows].to(torch.int16), bank_steps[torch.as_tensor(uniq)]]),
             "cxyz": torch.cat([xyz[:cand_rows], torch.as_tensor(bank_xyz[uniq], dtype=torch.float32)]),
             "rxyz": xyz[torch.as_tensor(rows)], "cand": torch.from_numpy(store_i.astype(np.int32)),
             "d2": torch.from_numpy(found["d2"].astype(np.float32)), "valid": torch.from_numpy(found["valid"]),
             "stage": torch.from_numpy(found["stage"].astype(np.int8)), "gap": torch.from_numpy(found["gap"].astype(np.int8))}
    got = gather_scene(store, torch.arange(len(rows)))
    got["q"] = q
    f = feats_of(got, slice(0, len(rows)))
    for key in ("values", "offsets", "logd", "log_d2_1"):
        assert torch.allclose(f[key], feats[key], atol=1e-5), key
    for key in ("gap", "valid", "stage"):
        assert torch.equal(f[key].long(), feats[key].long()), key


def test_fcgs_scene_memory_head_starts_as_e084_s_head_and_reads_the_new_values():
    """SceneMemoryHead: at the start the same outputs as E084's M head of the same seed for candidates within the
    part (the new input columns are 0); two more inputs (the bank's gap, the stage-0 row's stage) and no other
    change of size; it reads bank candidates and stage-0 rows (their outputs differ once the new columns move);
    the passes without gradients give the same outputs."""
    import numpy as np
    import torch

    from gsclab.fcgs_memory import MemoryHead, Positions
    from gsclab.fcgs_scene_memory import BankView, SceneMemoryHead, scene_features, scene_near, scene_offsets

    g = torch.Generator().manual_seed(4)
    n, k = 900, 64
    cum = [0, 150, 300, 600, n]
    xyz = torch.rand(n, 3, generator=g)
    pos = Positions(xyz, cum)
    q = torch.ones(48)
    sym = torch.randint(-5, 5, (n, 48), generator=g).float()
    rows = np.arange(n)
    e084 = scene_near(pos, rows, k, None)
    f_in = scene_features(sym, q, e084, scene_offsets(pos, rows, e084, None), "cpu", None)
    ys = [torch.randn(n, 512, generator=g) for _ in range(3)]
    m = MemoryHead("feq", "memory", k=k, components=16, width=256, key_dim=64, heads=4, seed=7)
    s = SceneMemoryHead("feq", k=k, components=16, width=256, key_dim=64, heads=4, seed=7)
    assert sum(p.numel() for p in s.parameters()) - sum(p.numel() for p in m.parameters()) == 2 * 256
    assert s.key[0].in_features == m.key[0].in_features + 1
    assert s.logit_head[0].in_features == m.logit_head[0].in_features + 1
    with torch.no_grad():
        for a, b in zip(m(ys, f_in, q), s(ys, f_in, q)):
            for x, y in zip(a, b):
                assert torch.allclose(x, y, rtol=1e-5, atol=1e-5)
    bank = BankView(torch.rand(500, 3, generator=g).double().numpy(),
                    torch.randint(-5, 5, (500, 48), generator=g).to(torch.int16), workers=1)
    found = scene_near(pos, rows, k, bank)
    f_b = scene_features(sym, q, found, scene_offsets(pos, rows, found, bank), "cpu", bank)
    assert found["valid"].all() and (found["stage"] == 0).any() and (f_b["gap"] == 3).any()
    with torch.no_grad():
        s.key[0].weight[:, -1] = 1.0
        s.logit_head[0].weight[:, -1] = 1.0
        s.logit_head[2].weight.normal_(std=0.05, generator=g)
        m.logit_head[2].weight.copy_(s.logit_head[2].weight)
        moved = s(ys, f_b, q)
        same_rows = torch.as_tensor(~found["bank"].any(1) & (found["stage"] > 0))
        base = m(ys, scene_features(sym, q, found, scene_offsets(pos, rows, found, bank), "cpu", bank, m_gaps=True), q)
        for (mm, wm, lm, _), (ms, ws, ls, _) in zip(base, moved):
            assert torch.allclose(lm[same_rows], ls[same_rows], rtol=1e-4, atol=1e-4)
            assert not torch.allclose(lm[~same_rows], ls[~same_rows])
            assert torch.isfinite(ls).all() and torch.isfinite(ms).all()
        lazy = s(ys, lambda a, b: {key: v[a:b] for key, v in f_b.items()}, q)
        for a, b in zip(moved, lazy):
            for x, y in zip(a, b):
                assert torch.equal(x, y)


def test_fcgs_scene_memory_bank_keeps_steps_and_maps_to_a_part_frame(tmp_path):
    """Bank: a part's rows in steps (int16; beyond the range refused) and world positions; a view puts them in a
    part's frame as FCGS clamps the part's rows; gaussians_in reads a PLY header's count; totals sums the stages."""
    import numpy as np
    import pytest
    import torch

    from gsclab.fcgs_scene_memory import Bank, gaussians_in, to_frame, totals

    bank = Bank()
    q = torch.tensor([0.5, 2.0])
    steps = torch.tensor([[1, -3], [40, 7], [0, 0]])
    world = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-5.0, 10.0, 0.5]])
    bank.add(world, steps.float() * q, q)
    bank.add(world[:1] + 0.25, steps[:1].float() * q, q)
    assert len(bank) == 4
    lower, upper = np.array([-1.0, -1.0, -1.0]), np.array([3.0, 3.0, 3.0])
    view = bank.view(lower, upper, workers=1)
    assert torch.equal(view.steps, torch.cat([steps, steps[:1]]).to(torch.int16))
    assert np.allclose(view.xyz, np.clip((np.concatenate([world, world[:1] + 0.25]) - lower) / (upper - lower), 0, 1))
    assert view.xyz.min() >= 0 and view.xyz.max() <= 1 and np.allclose(to_frame(world, lower, upper)[1], [0.5, 0.75, 1.0])
    with pytest.raises(ValueError):
        Bank().add(world[:1], torch.tensor([[40000.0, 0.0]]), torch.ones(2))
    ply = tmp_path / "s.ply"
    ply.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1234567\nproperty float x\nend_header\n")
    assert gaussians_in(ply) == 1234567
    parts = {0: {s: {"stages": [{"fm": 1.0, "S": 0.5}, {"fm": 2.0, "S": 1.0}]} for s in ("fea", "feq", "geo")},
             1: {s: {"stages": [{"fm": 4.0, "S": 3.0}]} for s in ("fea", "feq", "geo")}}
    t = totals(parts, ["fm", "S"])
    assert t["geo"] == {"fm": 7.0, "S": 4.5}


def test_fcgs_scene_memory_analysis_reads_the_note_s_rules(tmp_path):
    """gsclab.analysis.fcgs_scene_memory: per scene s = 100 (B_M - B_X) / B_M on the main symbols, the seeds
    averaged; criteria 1-4 (2 SE, leave one out, each seed, 0.5 %); a saving under 0.5 % with 1-3 is a small effect;
    the parts after the first can be read alone; phase 1's block waits for its four runs."""
    import json

    from gsclab.analysis import fcgs_scene_memory as sm

    def part(fm, **variants):
        return {s: {"stages": [{"fm": fm / 2, **{k: v / 2 for k, v in variants.items()}}] * 2} for s in sm.STREAMS}

    def scenes(n, gain_s, gain_ms, seed):
        out = {}
        for i in range(n):
            b = 1000.0 + 10 * i
            wobble = 0.1 * ((i + seed) % 3 - 1)
            m = b * 0.96
            out[f"sc{i}"] = {"0": part(b, M=m, MS=m, S=m * (1 - (gain_s + wobble) / 200), M_coded=m, MS_coded=m,
                                       S_coded=m * (1 - (gain_s + wobble) / 200)),
                             "1": part(b, M=m, MS=m * (1 - gain_ms / 100), S=m * (1 - (gain_s + wobble) / 100),
                                       M_coded=m, MS_coded=m * (1 - gain_ms / 100),
                                       S_coded=m * (1 - (gain_s + wobble) / 100))}
        return out

    ph2 = tmp_path / "phase2" / "lmb0.0004"
    for seed in (0, 1):
        for arm in ("S", "M"):
            (ph2 / f"{arm}_seed{seed}").mkdir(parents=True)
            (ph2 / f"{arm}_seed{seed}" / "results.json").write_text(
                json.dumps({"fcgs": {"scenes": scenes(20, 2.0, 0.3, seed)}}))
    lines = "\n".join(sm.phase2_lines(ph2))
    assert "| H85-S | S vs M |" in lines and "**成り立つ**" in lines
    assert "| H85-E | MS vs M |" in lines and "**小さな効き目**" in lines
    per_seed = {0: {"a": 1.0, "b": 2.0, "c": 3.0}, 1: {"a": 1.0, "b": 2.0, "c": -9.0}}
    r = sm.criteria(per_seed)
    assert r["seed_means"][1] < 0 and not r["criteria"]["3"] and r["verdict"] == "成り立たない"
    parts = scenes(1, 2.0, 0.3, 0)["sc0"]
    assert abs(sm.bits(parts, "fm") - 6000.0) < 1e-9 and abs(sm.bits(parts, "fm", lambda k: k >= 1) - 3000.0) < 1e-9
    later = sm.savings({"x": parts}, {"x": parts}, "M", "MS", lambda k: k >= 1)
    assert abs(later["x"] - 0.3) < 1e-9
    ph1 = tmp_path / "phase1" / "lmb0.0004"
    assert "揃ってから" in "\n".join(sm.phase1_lines(ph1))
    for seed in (0, 1):
        (ph1 / f"S_seed{seed}").mkdir(parents=True)
        (ph1 / f"S_seed{seed}" / "results.json").write_text(json.dumps({"fcgs": {
            "dev": scenes(5, 2.0, 0.3, seed), "train_seconds": 10, "head_parameters": {"fea": 1, "feq": 2, "geo": 3}}}))
        (ph1 / f"M_seed{seed}_dev").mkdir(parents=True)
        (ph1 / f"M_seed{seed}_dev" / "results.json").write_text(json.dumps({"fcgs": {"scenes": scenes(5, 2.0, 0.3, seed)}}))
    block = "\n".join(sm.phase1_lines(ph1))
    assert "| S vs M |" in block and "| MS vs M |" in block and "S・seed 1" in block


def _posterior_data(seed=0, n=5, c=6, k=7, m=3, nb=2, copy_row=True):
    """Random tensors shaped as one channel group of a piece: symbols, steps, FM's components, the head's outputs."""
    import torch

    g = torch.Generator().manual_seed(seed)
    q = torch.ones(n, c)
    values = torch.randint(-3, 4, (n, k, c), generator=g).float()
    top = torch.stack([torch.randperm(k, generator=g)[:m] for _ in range(n)])
    x = torch.randint(-3, 4, (n, c), generator=g).float()
    if copy_row:
        x[0] = values[0, top[0, 1]]                                   # row 0 copies its component 1 exactly
    sub = [(torch.randn(n, c, generator=g), torch.rand(n, c, generator=g) + 0.5, torch.randn(n, c, generator=g))
           for _ in range(nb)]
    means = torch.gather(values, 1, top[..., None].expand(-1, -1, c))
    mem = (means, torch.full((n, c), 0.3), torch.randn(n, c, generator=g),
           torch.log_softmax(torch.randn(n, m, generator=g), -1))
    return x, q, sub, mem, values, top


def test_fcgs_posterior_weights_start_as_e084_s_mixture_and_follow_bayes_rule_channel_by_channel():
    """The posterior form: with tau = beta = 0 (or before any symbol of the row) its weights are E084's mixture
    (group_bits); with blocks of one channel its bits equal a plain loop over the channels of Bayes' rule (C: over the
    components with the candidates' mixtures; F: over FM and the components with their own likelihoods); a block's
    weights do not read the block's symbols nor later ones (a decoder that fills them in block by block gets the same
    bits and state); a colour match lifts its component."""
    import torch

    from gsclab import fcgs_posterior as fp
    from gsclab.fcgs_memory import _normal_mass, group_bits

    x, q, sub, mem, values, top = _posterior_data()
    n, c = x.shape
    k = values.shape[1]
    want = group_bits(x, q, sub, mem).double()
    for form in ("C", "F"):
        post = fp.Posterior(form=form, tau=0.0, block=2)
        bits, _, _ = fp.group_posterior(post, x, q, sub, mem, values, top, fp.zero_state(n, k, "cpu"), None)
        assert torch.allclose(bits, want, atol=1e-5), form
    # blocks of one channel against a plain loop (float64), tau 0.7
    tau = 0.7
    L = torch.stack([s[2] for s in sub], -1).double()
    share = torch.softmax(torch.cat([L, mem[2][..., None].double()], -1), -1)[..., -1]
    p_fm = (torch.softmax(L, -1) * torch.stack([_normal_mass(x, mu, sc, q) for mu, sc, _ in sub], -1).double()).sum(-1)
    kern = _normal_mass(x[..., None], values.transpose(1, 2), mem[1][..., None], q[..., None]).double()   # [n, c, k]
    lik = (1 - share)[..., None] * p_fm[..., None] + share[..., None] * kern
    for form in ("C", "F"):
        ref = torch.zeros(n, c, dtype=torch.float64)
        for r in range(n):
            for ch in range(c):
                kk = top[r]
                prior = mem[3][r].double()
                if form == "C":
                    ev = torch.log(lik[r, :ch][:, kk]).sum(0)
                    pi = torch.softmax(prior + tau * ev, -1)
                    p = (1 - share[r, ch]) * p_fm[r, ch] + share[r, ch] * (pi * kern[r, ch, kk]).sum()
                else:
                    a = torch.log(1 - share[r, ch]) + tau * torch.log(p_fm[r, :ch]).sum()
                    b = torch.log(share[r, ch]) + prior + tau * torch.log(kern[r, :ch][:, kk]).sum(0)
                    z = torch.softmax(torch.cat([a[None], b]), -1)
                    p = z[0] * p_fm[r, ch] + (z[1:] * kern[r, ch, kk]).sum()
                ref[r, ch] = -torch.log2(p.clamp_min(1e-9))
        post = fp.Posterior(form=form, tau=tau, block=1)
        bits, state, _ = fp.group_posterior(post, x, q, sub, mem, values, top, fp.zero_state(n, k, "cpu"), None)
        assert torch.allclose(bits, ref, atol=1e-6), (form, (bits - ref).abs().max())
        assert bits[0].sum() < want[0].sum()                    # the copying row costs less than under E084's mixture
        assert torch.allclose(state["mix"], torch.log(lik).sum(1)) and torch.allclose(state["fm"], torch.log(p_fm).sum(1))
        # a decoder: zeros in, each block's symbols handed back by the coder
        dec = lambda cols, xb, qb, lists: x[:, cols]                     # noqa: E731
        b2, s2, x2 = fp.group_posterior(post, torch.zeros_like(x), q, sub, mem, values, top,
                                        fp.zero_state(n, k, "cpu"), None, dec)
        assert torch.equal(x2, x) and torch.allclose(b2, bits) and all(torch.allclose(s2[t], state[t]) for t in state)
    # blocks of two channels: the second channel of a block reads only the blocks before
    post = fp.Posterior(form="C", tau=tau, block=2)
    b_blk, _, _ = fp.group_posterior(post, x, q, sub, mem, values, top, fp.zero_state(n, k, "cpu"), None)
    assert torch.allclose(b_blk[:, :2], want[:, :2], atol=1e-5)          # the first block: nothing decoded before
    # the colour match lifts the matched component (row 0's copy)
    match = torch.zeros(n, mem[3].shape[1], dtype=torch.float64)
    match[0, 1] = 1.0
    for form in ("C", "F"):
        lifted = fp.Posterior(form=form, tau=tau, block=1, beta=6.0)
        plain = fp.Posterior(form=form, tau=tau, block=1)
        b1, _, _ = fp.group_posterior(lifted, x, q, sub, mem, values, top, fp.zero_state(n, k, "cpu"), match)
        b0, _, _ = fp.group_posterior(plain, x, q, sub, mem, values, top, fp.zero_state(n, k, "cpu"), match)
        assert b1[0].sum() < b0[0].sum() and torch.allclose(b1[1:], b0[1:])


def test_fcgs_posterior_colour_ids_and_lists():
    """Colour ids: equal colour symbols of the same kind share an id, other rows (and the other kind) do not; the
    coder's lists carry FM's components then the memory's, with the block's weights."""
    import torch

    from gsclab import fcgs_posterior as fp

    lat = torch.tensor([[1.0, 2.0], [1.0, 2.0], [0.0, 2.0]])
    feq = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    mask_fea = torch.tensor([True, False, True, True, False])
    mask_feq = ~mask_fea
    ids = fp.colour_ids(lat, feq, mask_fea, mask_feq, "cpu")
    assert ids[0] == ids[2] and ids[0] != ids[3] and ids[1] == ids[4] and ids[1] != ids[0]
    cand = torch.tensor([[2, 3, -1], [4, 0, 3]])
    assert fp.colour_match(ids, torch.tensor([0, 1]), cand).tolist() == [[True, False, False], [True, False, False]]
    x, q, sub, mem, values, top = _posterior_data()
    post = fp.Posterior(form="F", tau=0.5, block=4)
    log_w = fp.block_log_weights(post, torch.stack([s[2] for s in sub], -1)[:, 0:4], mem[2][:, 0:4], mem[3],
                                 fp.zero_state(5, 7, "cpu"), top, None)
    means, scales, probs = fp.block_lists(sub, mem, slice(0, 4), log_w)
    assert len(means) == len(scales) == len(probs) == len(sub) + mem[0].shape[1]
    assert torch.allclose(torch.stack(probs).sum(0), torch.ones(20), atol=1e-6)
    assert torch.equal(means[len(sub) + 1], mem[0][:, 1, 0:4].reshape(-1))
    plan = fp.plan_of({"post_feq": "C,0.5,4", "post_geo": "F,0.25,2,6"})
    assert plan == {"fea": None, "feq": fp.Posterior("C", 0.5, 4, 0.0), "geo": fp.Posterior("F", 0.25, 2, 6.0)}
    assert fp.Posterior.of("none") is None and fp.plan_record(plan)["geo"]["beta"] == 6.0


def test_dl3dv_gs_heldout_late_draws_heldout100f_by_its_rule():
    """heldout100f (E086's phase 2): the training list minus E069's 500, heldout100 and heldout100b .. e (5,839
    scenes), default_rng(20261219), 100 scenes disjoint from every earlier set and the official test list; the
    earlier module's own sets are unchanged."""
    from gsclab import dl3dv_gs, dl3dv_gs_heldout_late as hl, dl3dv_gs_heldout_more as hm

    if not hm.E069_MANIFEST.exists():
        pytest.skip("no E069 manifest on this machine")
    candidates = hl.pool("heldout100f")
    assert len(candidates) == 5839 and candidates == sorted(candidates)
    picked = hl.picked("heldout100f")
    assert picked == hm.draw(candidates, hm.COUNT, 20261219)
    ids = {p["scene_id"] for p in picked}
    earlier = set()
    for name in ("heldout100", "heldout100b", "heldout100c", "heldout100d", "heldout100e"):
        earlier |= {r["scene_id"] for r in hm.picked(name)}
    used = {r["scene_id"] for r in json.loads(hm.E069_MANIFEST.read_text())["train"]}
    test = {scene for _, scene in dl3dv_gs.official("test")}
    assert len(ids) == 100 and not ids & earlier and not ids & used and not ids & test
    assert hm.DRAWS["heldout100e"] == (20261218, ("heldout100", "heldout100b", "heldout100c", "heldout100d"), "E085",
                                       5939)


def test_fcgs_posterior_source_analysis_applies_e086_s_rule(tmp_path):
    """E086's block: s_i on the main symbols' coder's bits (coded_m vs coded), the two seeds averaged; 1-4 (3: each
    seed's mean > 0); a small effect when only 4 fails; nothing is judged before both seeds are in; phase 1 lists
    the description."""
    import json

    from gsclab.analysis import fcgs_posterior_source as ap

    def write(folder, seed, cut, n=30, noise=0.0, suffix=""):
        d = folder / f"P_seed{seed}{suffix}"
        d.mkdir(parents=True, exist_ok=True)
        scenes = {}
        for i in range(n):
            c = cut * (1 + (noise if i % 2 else -noise))
            scenes[f"h{i:02d}"] = {s: {"ideal": 990.0 * (1 - c / 100), "m": 990.0, "fm": 1030.0, "rows": 5,
                                       "coded": 1000.0 * (1 - c / 100), "coded_m": 1000.0} for s in ap.STREAMS}
        (d / "results.json").write_text(json.dumps({"fcgs": {"scenes": scenes}}))

    ph2 = tmp_path / "phase2"
    assert "揃ってから" in "\n".join(ap.phase2_lines(ph2))
    write(ph2, 0, 0.8, suffix="_40k")
    assert "揃ってから" in "\n".join(ap.phase2_lines(ph2))
    write(ph2, 1, 0.6, suffix="_40k")
    text = "\n".join(ap.phase2_lines(ph2))
    assert "**成り立つ**" in text and "+0.800 / +0.600" in text
    write(ph2, 1, 0.1, suffix="_40k")                                 # mean 0.45: 1-3 only
    assert "**小さな効き目**" in "\n".join(ap.phase2_lines(ph2))
    write(ph2, 1, -0.1, suffix="_40k")                                # seed 1's mean < 0: 3 fails
    assert "**成り立たない**" in "\n".join(ap.phase2_lines(ph2))
    ph1 = tmp_path / "phase1"
    assert "まだない" in "\n".join(ap.phase1_lines(ph1))
    write(ph1, 0, 1.0)
    text = "\n".join(ap.phase1_lines(ph1))
    assert "P vs M（実バイト、主な記号）：+1.000" in text and "実バイト / 理想のビット（P）" in text


def test_fcgs_posterior_group_container_round_trip_on_the_gpu():
    """GroupWriter / GroupReader with FCGS's arithmetic coder (needs CUDA and FCGS's extension; skipped otherwise):
    random mixtures over a group coded in blocks into one file and decoded block by block give back the symbols,
    and cost what FCGS's own one-call coder costs when the chunk counts are equal (blocks of 8,192 symbols)."""
    import tempfile

    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA (FCGS's arithmetic coder)")
    pytest.importorskip("arithmetic")
    from gsclab import fcgs_posterior as fp

    g = torch.Generator(device="cuda").manual_seed(0)
    n, C, S, B = 2048, 16, 4, 5
    q = torch.full((n, C), 0.25, device="cuda")
    means = [torch.randn(n, C, device="cuda", generator=g) * 2 for _ in range(B)]
    scales = [torch.rand(n, C, device="cuda", generator=g) * 0.8 + 0.1 for _ in range(B)]
    w = torch.softmax(torch.randn(n, C, B, device="cuda", generator=g), -1)
    x = torch.round((means[0] + scales[0] * torch.randn(n, C, device="cuda", generator=g)) / q) * q
    with tempfile.TemporaryDirectory() as d:
        writer, lists = fp.GroupWriter(x, q), []
        for cols in fp.blocks(C, S):
            li = ([m[:, cols].contiguous().view(-1) for m in means], [s[:, cols].contiguous().view(-1) for s in scales],
                  [w[:, cols, k].float().contiguous().view(-1) for k in range(B)])
            lists.append((cols, li))
            writer.block(cols, x[:, cols], q[:, cols], li)
        writer.write(d + "/g.b")
        reader, out = fp.GroupReader(d + "/g.b"), torch.zeros_like(x)
        for cols, li in lists:
            out[:, cols] = reader.block(cols, None, q[:, cols], li)
        whole = fp.code_file(x, q, ([m.contiguous().view(-1) for m in means], [s.contiguous().view(-1) for s in scales],
                                    [w[..., k].float().contiguous().view(-1) for k in range(B)]), d + "/f.b")
    assert torch.equal(out, x) and reader.pos == len(reader.data) and writer.bits == whole


def test_fcgs_window_memory_candidates_read_every_row_before_the_sub_stage():
    """The window's candidates (gsclab.fcgs_window_memory): sub-stages start at piece boundaries inside each stage;
    a row's candidates are the k nearest (3D) of the part's rows before its sub-stage (a brute force agrees), a
    candidate of the row's own stage carries OWN_GAP + 1, a stage-0 row keeps its stage; one sub-stage per stage is
    E084's candidates; with a bank (E085's scene_near) the bank's rows join; the features read the own stage as
    OWN_GAP and the bank as BANK_GAP, and E084's M head's view reads them as the gaps 1 and 3."""
    import numpy as np
    import torch

    from gsclab.fcgs_memory import Positions
    from gsclab.fcgs_scene_memory import BANK_GAP, BankView, scene_near, scene_offsets
    from gsclab.fcgs_window_memory import OWN_GAP, WindowPositions, sub_stage_starts, window_features

    g = torch.Generator().manual_seed(5)
    n, k, chunk, nb = 700, 16, 16, 300
    cum = [0, 100, 250, 450, n]
    starts = sub_stage_starts(cum, 4, chunk)
    for st in starts:
        stage = int(np.searchsorted(np.asarray(cum[1:]), st, side="right"))
        assert (st - cum[stage]) % chunk == 0 and cum[stage] <= st < cum[stage + 1]
    assert set(cum[:4]) <= set(starts.tolist()) and len(starts) == 16
    assert sub_stage_starts([0, 10, 20, 40, 41], 4, 16).tolist() == [0, 10, 20, 40]
    xyz = torch.rand(n, 3, generator=g)
    x = xyz.double().numpy()
    wpos = WindowPositions(xyz, cum, 4, chunk, workers=1)
    rows = np.arange(n)
    found = wpos.near(rows, k)
    st = np.searchsorted(np.asarray(cum[1:4]), rows, side="right")
    u = np.searchsorted(starts, rows, side="right") - 1
    assert np.array_equal(found["stage"], st) and np.array_equal(found["valid"], starts[u] >= k)
    for t in np.nonzero(found["valid"])[0]:
        before = np.arange(starts[u[t]])
        d = ((x[before] - x[t]) ** 2).sum(1)
        ref = np.argsort(d, kind="stable")[:k]
        assert np.array_equal(found["i"][t], ref) and np.allclose(found["d2"][t], d[ref])
        cs = np.searchsorted(np.asarray(cum[1:4]), ref, side="right")
        assert np.array_equal(found["gap"][t], np.where(cs == st[t], OWN_GAP + 1, st[t] - cs))
    assert (found["valid"] & (st == 0)).any() and (found["gap"] == OWN_GAP + 1).any()
    one = WindowPositions(xyz, cum, 1, chunk, workers=1).near(rows, k)
    e084 = Positions(xyz, cum, workers=1).near(rows, k)
    assert all(np.array_equal(one[key], e084[key]) for key in e084)
    bank_xyz = torch.rand(nb, 3, generator=g).double().numpy()
    bank_steps = torch.randint(-40, 40, (nb, 3), generator=g).to(torch.int16)
    view = BankView(bank_xyz, bank_steps, workers=1)
    both = scene_near(wpos, rows, k, view)
    assert both["valid"].all() and both["bank"].any() and (both["gap"] == OWN_GAP + 1).any()
    assert np.array_equal(both["gap"][both["bank"]], np.full(both["bank"].sum(), BANK_GAP + 1))
    q = torch.tensor([0.5, 0.25, 1.0])
    steps = torch.randint(-40, 40, (n, 3), generator=g)
    offsets = scene_offsets(wpos, rows, both, view)
    f = window_features(steps.float() * q, q, both, offsets, "cpu", view)
    m = window_features(steps.float() * q, q, both, offsets, "cpu", view, m_view=True)
    own = torch.as_tensor(both["gap"] == OWN_GAP + 1)
    bank = torch.as_tensor(both["bank"])
    assert (f["gap"][own] == OWN_GAP).all() and (f["gap"][bank] == BANK_GAP).all()
    assert (m["gap"][own] == 0).all() and (m["gap"][bank] == 2).all()
    rest = ~own & ~bank
    assert torch.equal(f["gap"][rest], m["gap"][rest]) and torch.equal(f["values"], m["values"])
    want = torch.where(bank[..., None], bank_steps[torch.as_tensor(np.where(both["bank"], both["i"], 0))].float(),
                       steps[torch.as_tensor(np.where(both["bank"], 0, both["i"]))].float()) * q
    assert torch.equal(f["values"], want)


def test_fcgs_window_memory_head_starts_as_s_head_and_reads_the_own_stage():
    """WindowMemoryHead: at the start the same outputs as E085's SceneMemoryHead (and so E084's M head) of the same
    seed; one more key input (the own stage's gap) and no other change of size; once that column moves, only rows
    with a candidate of their own stage change; passes without gradients give the same outputs."""
    import numpy as np
    import torch

    from gsclab.fcgs_scene_memory import SceneMemoryHead, scene_near, scene_offsets
    from gsclab.fcgs_window_memory import OWN_GAP, WindowMemoryHead, WindowPositions, window_features

    g = torch.Generator().manual_seed(6)
    n, k = 900, 64
    cum = [0, 150, 300, 600, n]
    xyz = torch.rand(n, 3, generator=g)
    q = torch.ones(48)
    sym = torch.randint(-5, 5, (n, 48), generator=g).float()
    rows = np.arange(n)
    wpos = WindowPositions(xyz, cum, 4, 32, workers=1)
    found = scene_near(wpos, rows, k, None)
    feats = window_features(sym, q, found, scene_offsets(wpos, rows, found, None), "cpu", None)
    ys = [torch.randn(n, 512, generator=g) for _ in range(3)]
    s = SceneMemoryHead("feq", k=k, components=16, width=256, key_dim=64, heads=4, seed=9)
    w = WindowMemoryHead("feq", k=k, components=16, width=256, key_dim=64, heads=4, seed=9)
    assert sum(p.numel() for p in w.parameters()) - sum(p.numel() for p in s.parameters()) == 256
    assert w.key[0].in_features == s.key[0].in_features + 1
    assert w.logit_head[0].in_features == s.logit_head[0].in_features
    no_own = dict(feats)
    no_own["gap"] = feats["gap"].clamp_max(2)
    with torch.no_grad():
        for a, b in zip(s(ys, no_own, q), w(ys, no_own, q)):
            for x, y in zip(a, b):
                assert torch.allclose(x, y, rtol=1e-5, atol=1e-5)
        base = w(ys, feats, q)
        w.key[0].weight[:, -1] = 1.0
        moved = w(ys, feats, q)
        has_own = torch.as_tensor((found["gap"] == OWN_GAP + 1).any(1) & found["valid"])
        assert has_own.any() and (~has_own & torch.as_tensor(found["valid"])).any()
        for (mb, wb, lb, gb), (mm, wm, lm, gm) in zip(base, moved):
            assert torch.equal(gb[~has_own], gm[~has_own]) and not torch.allclose(gb[has_own], gm[has_own])
        lazy = w(ys, lambda a, b: {key: v[a:b] for key, v in feats.items()}, q)
        for a, b in zip(moved, lazy):
            for x, y in zip(a, b):
                assert torch.equal(x, y)


def test_fcgs_window_memory_training_store_gives_the_evaluation_features():
    """kept_part_window's store layout (every row of the part, then the bank rows some kept row reads), read through
    E085's gather_scene and E084's feats_of, gives the evaluation's window_features."""
    import numpy as np
    import torch

    from gsclab.fcgs_memory_train import feats_of
    from gsclab.fcgs_scene_memory import BankView, gather_scene, scene_near, scene_offsets
    from gsclab.fcgs_window_memory import WindowPositions, window_features

    g = torch.Generator().manual_seed(7)
    n, k, nb = 600, 16, 200
    cum = [0, 100, 220, 400, n]
    xyz = torch.rand(n, 3, generator=g)
    q = torch.tensor([0.5, 0.25, 1.0])
    steps = torch.randint(-40, 40, (n, 3), generator=g)
    bank_xyz = torch.rand(nb, 3, generator=g).double().numpy()
    bank_steps = torch.randint(-40, 40, (nb, 3), generator=g).to(torch.int16)
    view = BankView(bank_xyz, bank_steps, workers=1)
    wpos = WindowPositions(xyz, cum, 4, 16, workers=1)
    rows = torch.randperm(n, generator=g)[:150].numpy()
    found = scene_near(wpos, rows, k, view)
    feats = window_features(steps.float() * q, q, found, scene_offsets(wpos, rows, found, view), "cpu", view)
    store_i = found["i"].copy()
    uniq, inv = np.unique(found["i"][found["bank"]], return_inverse=True)
    store_i[found["bank"]] = n + inv
    store = {"ctx": torch.zeros(len(rows), 2), "hyper": torch.zeros(len(rows), 2), "x": torch.zeros(len(rows), 3),
             "q": q, "symbols": torch.cat([steps.to(torch.int16), bank_steps[torch.as_tensor(uniq)]]),
             "cxyz": torch.cat([xyz, torch.as_tensor(bank_xyz[uniq], dtype=torch.float32)]),
             "rxyz": xyz[torch.as_tensor(rows)], "cand": torch.from_numpy(store_i.astype(np.int32)),
             "d2": torch.from_numpy(found["d2"].astype(np.float32)), "valid": torch.from_numpy(found["valid"]),
             "stage": torch.from_numpy(found["stage"].astype(np.int8)),
             "gap": torch.from_numpy(found["gap"].astype(np.int8))}
    got = gather_scene(store, torch.arange(len(rows)))
    got["q"] = q
    f = feats_of(got, slice(0, len(rows)))
    for key in ("values", "offsets", "logd", "log_d2_1"):
        assert torch.allclose(f[key], feats[key], atol=1e-5), key
    for key in ("gap", "valid", "stage"):
        assert torch.equal(f[key].long(), feats[key].long()), key


def test_fcgs_window_memory_analysis_reads_the_note_s_rules(tmp_path):
    """gsclab.analysis.fcgs_window_memory: phase 2's H87-W (W vs E085's S) and H87-P (WP vs W) on the coder's bits
    with E085's criteria 1-4, the seeds averaged per scene; the blocks wait for their runs; phase 1 reads W's runs and,
    when they exist, E085's S and M on dev."""
    import json

    from gsclab.analysis import fcgs_window_memory as wm

    streams = ("fea", "feq", "geo")

    def part(fm, **variants):
        return {s: {"stages": [{"fm": fm / 2, **{k: v / 2 for k, v in variants.items()}}] * 2} for s in streams}

    def scenes(n, gain_w, gain_p, seed):
        out = {}
        for i in range(n):
            b = 1000.0 + 10 * i
            wobble = 0.1 * ((i + seed) % 3 - 1)
            m = b * 0.96
            s_ = m * 0.98
            w_ = s_ * (1 - (gain_w + wobble) / 100)
            p_ = w_ * (1 - gain_p / 100)
            rec = part(b, M=m, MS=m, S=s_, W=w_, WP=p_, M_coded=m, MS_coded=m, S_coded=s_, W_coded=w_, WP_coded=p_)
            out[f"sc{i}"] = {"0": rec, "1": rec}
        return out

    e085 = tmp_path / "E085"
    e087 = tmp_path / "E087"
    ph2, ph2_85 = e087 / "phase2" / "lmb0.0004", e085 / "phase2" / "lmb0.0004"
    assert "揃ってから" in "\n".join(wm.phase2_lines(ph2, ph2_85))
    for seed in (0, 1):
        for root, arm in ((ph2, "W"), (ph2_85, "S"), (ph2_85, "M")):
            (root / f"{arm}_seed{seed}").mkdir(parents=True)
            (root / f"{arm}_seed{seed}" / "results.json").write_text(
                json.dumps({"fcgs": {"scenes": scenes(20, 1.5, 0.3, seed)}}))
    lines = "\n".join(wm.phase2_lines(ph2, ph2_85))
    assert "| H87-W | W vs S |" in lines and "| H87-P | WP vs W |" in lines
    assert lines.count("**成り立つ**") == 1 and "**小さな効き目**" in lines
    assert "W vs M（実バイト）" in lines and "WP vs FM（理想のビット）" in lines
    assert "40組のシーンとseedの最大の相対差 0.0e+00" in lines
    ph1, ph1_85 = e087 / "phase1" / "lmb0.0004", e085 / "phase1" / "lmb0.0004"
    assert "揃ってから" in "\n".join(wm.phase1_lines(ph1, ph1_85))
    for seed in (0, 1):
        (ph1 / f"W_seed{seed}").mkdir(parents=True)
        (ph1 / f"W_seed{seed}" / "results.json").write_text(json.dumps({"fcgs": {
            "dev": scenes(5, 1.5, 0.3, seed), "train_seconds": 10, "head_parameters": {"fea": 1, "feq": 2, "geo": 3}}}))
        (ph1 / f"W_seed{seed}_dev").mkdir(parents=True)
        (ph1 / f"W_seed{seed}_dev" / "results.json").write_text(json.dumps({"fcgs": {"scenes": scenes(5, 1.5, 0.3, seed)}}))
    block = "\n".join(wm.phase1_lines(ph1, ph1_85))
    assert "| WP vs W |" in block and "| W vs S |" not in block and "W・seed 1" in block
    for seed in (0, 1):
        (ph1_85 / f"S_seed{seed}").mkdir(parents=True)
        (ph1_85 / f"S_seed{seed}" / "results.json").write_text(json.dumps({"fcgs": {"dev": scenes(5, 1.5, 0.3, seed)}}))
        (ph1_85 / f"M_seed{seed}_dev").mkdir(parents=True)
        (ph1_85 / f"M_seed{seed}_dev" / "results.json").write_text(json.dumps({"fcgs": {"scenes": scenes(5, 1.5, 0.3, seed)}}))
    block = "\n".join(wm.phase1_lines(ph1, ph1_85))
    assert "| W vs S | +1.5" in block and "| W vs M |" in block
    assert "10組のシーンとseedの最大の相対差 0.0e+00" in block


def test_fcgs_window_memory_plan_records_the_posterior_in_every_stream(tmp_path):
    """gsclab.fcgs_window_memory.mixture_as_posterior: under E086's plan (fea keeps the mixture), fea's stages hold
    <v>P = <v> (and <v>P_coded = <v>_coded), so that the analysis sums WP over the three streams; without it fea has
    no WP key and the analysis could not read a real evaluation."""
    import json

    import pytest

    from gsclab import fcgs_window_memory as WM
    from gsclab.analysis import fcgs_window_memory as wm
    from gsclab.analysis.fcgs_scene_memory import bits

    def stream(post, coded=True):
        st = {"rows": 10, "fm": 100.0, "W": 90.0, "S": 95.0}
        if coded:
            st.update(W_coded=91, S_coded=96)
        if post:
            st.update(WP=85.0, SP=93.0)
            if coded:
                st.update(WP_coded=86, SP_coded=94)
        return {"stages": [dict(st) for _ in range(4)]}

    rec = {"fea": stream(False), "feq": stream(True), "geo": stream(True)}
    with pytest.raises(KeyError):
        bits({"0": rec}, "WP")
    WM.mixture_as_posterior(rec["fea"]["stages"], ["W", "S"], coded=True)
    for st in rec["fea"]["stages"]:
        assert st["WP"] == st["W"] and st["WP_coded"] == st["W_coded"] and st["SP"] == st["S"]
    assert bits({"0": rec}, "WP") == 4 * (90.0 + 85.0 + 85.0)
    assert bits({"0": rec}, "WP_coded") == 4 * (91 + 86 + 86)
    ideal = stream(False, coded=False)
    WM.mixture_as_posterior(ideal["stages"], ["W"], coded=False)
    assert ideal["stages"][0]["WP"] == 90.0 and "WP_coded" not in ideal["stages"][0]
    e087, e085 = tmp_path / "E087" / "phase2" / "lmb0.0004", tmp_path / "E085" / "phase2" / "lmb0.0004"
    for seed in (0, 1):
        scenes = {}
        for i in range(4):
            r = json.loads(json.dumps(rec))
            for s in r.values():
                for st in s["stages"]:
                    st["W_coded"] -= 0.2 * i + seed
            scenes[f"sc{i}"] = {"0": r}
        for root, arm in ((e087, "W"), (e085, "S")):
            (root / f"{arm}_seed{seed}").mkdir(parents=True)
            (root / f"{arm}_seed{seed}" / "results.json").write_text(json.dumps({"fcgs": {"scenes": scenes}}))
    lines = "\n".join(wm.phase2_lines(e087, e085))
    assert "| H87-W | W vs S |" in lines and "| H87-P | WP vs W |" in lines
    assert "8組のシーンとseedの最大の相対差 0.0e+00" in lines
    worse = json.loads((e087 / "W_seed1" / "results.json").read_text())
    worse["fcgs"]["scenes"]["sc0"]["0"]["geo"]["stages"][0]["fm"] += 3.0
    (e087 / "W_seed1" / "results.json").write_text(json.dumps(worse))
    assert "最大の相対差 2.5e-03" in "\n".join(wm.phase2_lines(e087, e085))  # 3 of 1,200 FM bits


def test_fcgs_neighbor_context_head_is_m_with_the_copying_replaced(monkeypatch):
    """E088's N (gsclab.fcgs_neighbor_context): the arm is registered in this process only (fcgs_memory_train's M,
    MC, R, L unchanged; N's candidates are M's); N starts with M's modules and M's weights for the same seed (the same
    keys, attention, widths and logits) and more parameters than M; its outputs have M's shapes; its rows with
    candidates depend on the candidates' symbols, its rows without candidates keep FM's bits (logit -1e9, as M's);
    the passes without gradients give the outputs of one pass; a gradient step reaches the attention, the values and
    the means MLP."""
    import numpy as np
    import torch

    from gsclab import fcgs_memory as fm
    from gsclab import fcgs_memory_train as T
    from gsclab import fcgs_neighbor_context as N
    from gsclab.fcgs_memory import MemoryHead, Positions, candidate_features, group_bits

    assert T.ARMS["N"] == ("context", "near", False)
    assert T.ARMS["M"] == ("memory", "near", False) and T.ARMS["L"] == ("mlp", None, False)
    g = torch.Generator().manual_seed(3)
    n = 1300
    assert n > fm.EVAL_ROWS
    xyz = torch.rand(n, 3, generator=g)
    pos = Positions(xyz, [0, 200, 400, 800, n])
    rows = np.arange(n)
    near = T.find(pos, rows, "N", 64, None)
    same = T.find(pos, rows, "M", 64, None)
    assert all(np.array_equal(near[k], same[k]) for k in ("i", "valid", "stage", "gap"))
    valid = torch.as_tensor(near["valid"])
    assert (~valid).sum() == 200 and valid.sum() == n - 200          # stage 0 has no candidates
    sym = torch.randint(-5, 5, (n, 48), generator=g).float()
    q = torch.ones(48)
    feats = candidate_features(sym, q, near, pos.offsets(rows, near), "cpu")
    ys = [torch.randn(n, 512, generator=g) for _ in range(3)]
    for s in ("fea", "feq", "geo"):
        a = sum(p.numel() for p in MemoryHead(s, "memory").parameters())
        b = N.ContextHead(s).numbers()
        assert 1.3 * a < b < 2.0 * a, (s, a, b)
    m_head, head = MemoryHead("feq", "memory", seed=5), N.ContextHead("feq", seed=5)
    shared = dict(m_head.named_parameters())
    for name, prm in head.named_parameters():                       # M's modules, M's initial weights
        if name in shared:
            assert torch.equal(prm, shared[name]), name
    with torch.no_grad():
        mo, no = m_head(ys, feats, q), head(ys, feats, q)
    for a, b in zip(mo, no):
        assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])  # widths and logits as M's at the start
    for prm in head.parameters():                 # leave the zero start: the outputs then depend on the inputs
        torch.nn.init.normal_(prm, std=0.05, generator=g)
    one = head(ys, feats, q)
    assert len(one) == 3
    for j, (means, width, logit, logw) in enumerate(one):
        c = len(range(head.slices[j].start, head.slices[j].stop, head.slices[j].step))
        assert means.shape == (n, 16, c) and width.shape == (n, c) and logit.shape == (n, c) and logw.shape == (n, 16)
        assert torch.allclose(logw.exp().sum(-1), torch.ones(n), atol=1e-5) and (width > 0).all()
        assert (logit[~valid] == -1e9).all() and (logit[valid] > -1e8).all()
    with torch.no_grad():
        passes = head(ys, feats, q)
        other = dict(feats)
        other["steps"] = feats["steps"] + 1.0     # every candidate's symbols moved by one step
        moved = head(ys, other, q)
    for a, b, c in zip(one, passes, moved):
        for x, y, z in zip(a, b, c):
            assert torch.allclose(x.detach(), y, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(b[0][valid], c[0][valid])            # the means read the candidates
    x = sym[:, head.slices[0]]
    loss = group_bits(x, torch.ones_like(x), [(torch.zeros_like(x), torch.ones_like(x), torch.zeros_like(x))],
                      one[0]).sum()
    loss.backward()
    assert head.query.weight.grad.abs().sum() > 0 and head.value.weight.grad.abs().sum() > 0
    assert head.means[0].weight.grad.abs().sum() > 0 and head.key[0].weight.grad.abs().sum() > 0
    cfg = {"candidates": 64, "components": 16, "width": 256, "key_dim": 64, "heads": 4}
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)      # CPU only
    heads = N.heads_of("N", 0, cfg)
    assert all(isinstance(h, N.ContextHead) for h in heads.values())
    assert all(type(h) is MemoryHead and h.form == "memory" for h in N.heads_of("M", 0, cfg).values())


def test_fcgs_copy_context_analysis_applies_e088_s_rule(tmp_path):
    """E088's block: s_i = 100 (B_N - B_M) / B_N on the main symbols' coder's bits, the two seeds averaged; 1-4 (3:
    each seed's mean > 0); a small effect when only 4 fails; nothing is judged before the four runs are in; FM's
    agreement of the two evaluations is reported; phase 1 lists N vs FM, N vs L, M vs N, M vs L when they exist."""
    import json

    from gsclab.analysis import fcgs_copy_context as ac

    def scenes(cut, n=30, noise=0.0, key="scenes"):
        out = {}
        for i in range(n):
            c = cut * (1 + (noise if i % 2 else -noise))
            out[f"h{i:02d}"] = {s: {"ideal": 990.0 * (1 - c / 100), "fm": 1030.0, "rows": 5,
                                    "coded": 1000.0 * (1 - c / 100)} for s in ac.STREAMS}
        return {"fcgs": {key: out}}

    def write(folder, name, cut, key="scenes"):
        d = folder / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "results.json").write_text(json.dumps(scenes(cut, key=key)))

    ph2 = tmp_path / "phase2"
    assert "揃ってから" in "\n".join(ac.phase2_lines(ph2))
    for seed in (0, 1):
        write(ph2, f"N_seed{seed}", 0.0)
    write(ph2, "M_seed0", 0.8)
    assert "揃ってから" in "\n".join(ac.phase2_lines(ph2))
    write(ph2, "M_seed1", 0.6)
    text = "\n".join(ac.phase2_lines(ph2))
    assert "**成り立つ**" in text and "+0.800 / +0.600" in text and "最大0.0e+00" in text
    write(ph2, "M_seed1", 0.1)                                         # mean 0.45: 1-3 only
    assert "**小さな効き目**" in "\n".join(ac.phase2_lines(ph2))
    write(ph2, "M_seed1", -0.1)                                        # seed 1's mean < 0: 3 fails
    assert "**成り立たない**" in "\n".join(ac.phase2_lines(ph2))
    ph1, e084 = tmp_path / "phase1", tmp_path / "e084"
    assert "まだない" in "\n".join(ac.phase1_lines(ph1, e084))
    write(ph1, "N_seed0_40k", 1.0, key="dev")
    text = "\n".join(ac.phase1_lines(ph1, e084))
    assert "N vs FM" in text and "N vs L" not in text
    write(e084, "M_seed0_40k", 2.0, key="dev")
    write(e084, "L_seed0_40k", 0.5, key="dev")
    text = "\n".join(ac.phase1_lines(ph1, e084))
    assert "N vs L" in text and "M vs N（写す形）：+1.0" in text and "M vs L" in text


def test_fcgs_memory_heldout_checks_its_set_and_codes_fm_beside_the_arm(monkeypatch, tmp_path):
    """E084's phase-2 module (gsclab.fcgs_memory_heldout, 2026-12-19): the set's ids must be its rule's draw (same
    scenes, same order), 100 distinct, outside every set it must not touch, with every ply present and hashed in the
    manifest; within fm_coded_beside, stream_bits also returns FM's coded bits ("coded_fm"), one FM call (mem None)
    per call of code_group with the same rows and group, the arm's own "coded" unchanged; outside it the functions
    are fcgs_memory_train's again."""
    import pytest

    from gsclab import fcgs_memory_heldout as MH
    from gsclab import fcgs_memory_train as T

    ids = [f"{i:064x}" for i in range(100)]
    MH.check_ids(ids, list(ids), {"other": {"f" * 64}})
    for bad, rule, others in ((ids[:99], ids[:99], {}), (ids[:99] + ids[:1], ids[:99] + ids[:1], {}),
                              (ids, ids[::-1], {}), (ids, ids, {"E069's 500": {ids[5]}})):
        with pytest.raises(AssertionError):
            MH.check_ids(bad, rule, others)
    present = tmp_path / "a.ply"
    present.write_bytes(b"x")
    MH.check_files(["a"], [present], {"scenes": {"a": {"ply_sha256": "00"}}})
    with pytest.raises(AssertionError):
        MH.check_files(["a"], [tmp_path / "missing.ply"], {"scenes": {"a": {"ply_sha256": "00"}}})
    with pytest.raises(AssertionError):
        MH.check_files(["a"], [present], {"scenes": {"a": {}}})

    calls = []

    def fake_code_group(x, q, sub, mem, stream, g, i, j):
        calls.append((stream, g, i, j, mem is None))
        return 10 if mem is None else 7

    def fake_stream_bits(model, extra, head, p, s, arm, cfg, part_key, coded):
        written = 0
        for g, i, j in ((1, 0, 0), (1, 0, 1), (2, 2048, 0)):
            if coded:
                written += T.code_group(None, None, [], ("mem",), s, g, i, j)
        return {"ideal": 1.0, "fm": 2.0, "rows": 3, **({"coded": written} if coded else {})}

    monkeypatch.setattr(T, "code_group", fake_code_group)
    monkeypatch.setattr(T, "stream_bits", fake_stream_bits)
    with MH.fm_coded_beside():
        out = T.stream_bits(None, None, None, {}, "geo", "M", {}, "k", True)
        assert out["coded"] == 3 * 7 and out["coded_fm"] == 3 * 10 and out["ideal"] == 1.0
        assert [c[:4] for c in calls[0::2]] == [c[:4] for c in calls[1::2]]          # FM's call, then the arm's
        assert all(c[4] for c in calls[0::2]) and not any(c[4] for c in calls[1::2])
        assert "coded_fm" not in T.stream_bits(None, None, None, {}, "geo", "M", {}, "k", False)
    assert T.code_group is fake_code_group and T.stream_bits is fake_stream_bits


def test_fcgs_memory_heldout_check_set_passes_on_heldout100b():
    """check_set on a set already drawn and fetched (E077's heldout100b): its file is its rule's draw, outside E069's
    500, FCGS's official test list and heldout100, every ply present and hashed (skipped where the data is absent)."""
    import json

    import pytest

    from gsclab import dl3dv_gs_heldout_more as H
    from gsclab import fcgs_memory_heldout as MH

    if not H.path_of("heldout100b").exists() or not H.manifest_of("heldout100b").exists():
        pytest.skip("heldout100b is not on this machine")
    from gsclab.fcgs_train import scene_id

    plys = MH.check_set("heldout100b")
    assert len(plys) == 100 and plys == H.plys("heldout100b")
    listed = [r["scene_id"] for r in json.loads(H.path_of("heldout100b").read_text())["scenes"]]
    assert [scene_id(p) for p in plys] == listed


def test_fcgs_center_offset_head_starts_as_m_and_learns_only_the_centres(monkeypatch, tmp_path):
    """E089's MO (gsclab.fcgs_center_offset): the arm is registered in this process only, with M's candidates; with
    M's weights for the same seed and the centre network's zero last layer, MO's outputs equal M's (means, widths,
    logits, weights); a moved centre network changes the means only (by its output times the steps), rows without
    candidates keep FM's bits; heads_of loads M's checkpoint (every key but the centre network's) and leaves only the
    centre network learning, which the gradient reaches."""
    import numpy as np
    import torch

    from gsclab import fcgs_center_offset as CO
    from gsclab import fcgs_memory as fm
    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_memory import MemoryHead, Positions, candidate_features

    assert T.ARMS["MO"] == ("offset", "near", False) and T.ARMS["M"] == ("memory", "near", False)
    g = torch.Generator().manual_seed(4)
    n = 900
    xyz = torch.rand(n, 3, generator=g)
    pos = Positions(xyz, [0, 150, 300, 600, n])
    rows = np.arange(n)
    near, same = T.find(pos, rows, "MO", 64, None), T.find(pos, rows, "M", 64, None)
    assert all(np.array_equal(near[k], same[k]) for k in ("i", "valid", "stage", "gap"))
    for s, channels in (("feq", 48), ("geo", 8)):
        sym = torch.randint(-5, 5, (n, channels), generator=g).float()
        q = torch.rand(channels, generator=g) + 0.5
        feats = candidate_features(sym, q, near, pos.offsets(rows, near), "cpu")
        groups = len(fm.channel_groups(s))
        ys = [torch.randn(n, 512, generator=g) for _ in range(groups)]
        m_head, head = MemoryHead(s, "memory", seed=7), CO.OffsetHead(s, seed=7)
        shared = dict(m_head.named_parameters())
        for name, prm in head.named_parameters():
            if name in shared:
                assert torch.equal(prm, shared[name]), name
        with torch.no_grad():
            mo, oo = m_head(ys, feats, q), head(ys, feats, q)
        for a, b in zip(mo, oo):
            assert all(torch.equal(x, y) for x, y in zip(a, b))        # MO starts as M exactly
        with torch.no_grad():
            head.centre[-1].weight.normal_(0, 0.1, generator=g)
            moved = head(ys, feats, q)
        for (m1, w1, l1, lw1), (m2, w2, l2, lw2) in zip(mo, moved):
            assert torch.equal(w1, w2) and torch.equal(l1, l2) and torch.equal(lw1, lw2)
            assert not torch.allclose(m1, m2)
        valid = torch.as_tensor(near["valid"])
        assert (moved[0][2][~valid] == -1e9).all()                       # stage 0: FM's bits
        nums = head.numbers()
        assert 0 < nums["centre"] < 0.2 * sum(p.numel() for p in m_head.parameters())
    # heads_of: M's checkpoint loaded, only the centre network learns
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)
    cfg = {"candidates": 64, "components": 16, "width": 256, "key_dim": 64, "heads": 4}
    m_heads = {s: MemoryHead(s, "memory", seed=1000 + 17 * i) for i, s in enumerate(T.STREAMS)}
    with torch.no_grad():
        for h in m_heads.values():
            for prm in h.parameters():
                prm.add_(0.01)                                           # "trained": differs from the seed's start
    path = tmp_path / "checkpoint.pt"
    torch.save({"heads": {s: h.state_dict() for s, h in m_heads.items()}}, path)
    heads = T.heads_of("MO", 1, dict(cfg, init_checkpoint=str(path)))
    for s, h in heads.items():
        assert isinstance(h, CO.OffsetHead)
        ref = dict(m_heads[s].named_parameters())
        for name, prm in h.named_parameters():
            if name.startswith("centre"):
                assert prm.requires_grad
            else:
                assert torch.equal(prm, ref[name]) and not prm.requires_grad, name
    assert not isinstance(T.heads_of("M", 1, cfg)["geo"], CO.OffsetHead)
    h = heads["geo"]
    sym = torch.randint(-5, 5, (n, 8), generator=g).float()
    q = torch.ones(8)
    feats = candidate_features(sym, q, near, pos.offsets(rows, near), "cpu")
    ys = [torch.randn(n, 512, generator=g) for _ in range(len(fm.channel_groups("geo")))]
    out = h(ys, feats, q)
    loss = sum(o[0].sum() for o in out)
    loss.backward()
    assert h.centre[-1].weight.grad is not None and h.centre[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for name, p in h.named_parameters() if not name.startswith("centre"))


def test_fcgs_center_offset_analysis_applies_e089_s_rule(tmp_path):
    """E089's block: s_i = 100 (B_M - B_MO) / B_M on the main symbols' coder's bits (M from E088's evaluation), the
    two seeds averaged; 1-4; the equivalence reading (mean + 2 SE < 0.25 % and each seed's mean < 0.25 %); nothing
    judged before the four runs are in; phase 1 lists MO vs FM and MO vs M and the curve's last 5,000 steps."""
    import json

    from gsclab.analysis import fcgs_center_offset as ac

    def scenes(cut, n=30, noise=0.0, key="scenes", coded_fm=False):
        out = {}
        for i in range(n):
            c = cut * (1 + (noise if i % 2 else -noise))
            out[f"h{i:02d}"] = {s: {"ideal": 990.0 * (1 - c / 100), "fm": 1030.0, "rows": 5,
                                    "coded": 1000.0 * (1 - c / 100), **({"coded_fm": 1040.0} if coded_fm else {})}
                                for s in ac.STREAMS}
        return {"fcgs": {key: out}}

    def write(folder, name, cut, key="scenes", noise=0.0, coded_fm=False):
        d = folder / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "results.json").write_text(json.dumps(scenes(cut, key=key, noise=noise, coded_fm=coded_fm)))

    ph2, e088 = tmp_path / "phase2", tmp_path / "e088"
    assert "揃ってから" in "\n".join(ac.phase2_lines(ph2, e088))
    for seed in (0, 1):
        write(e088, f"M_seed{seed}", 0.0)
    write(ph2, "MO_seed0", 0.8, coded_fm=True)
    assert "揃ってから" in "\n".join(ac.phase2_lines(ph2, e088))
    write(ph2, "MO_seed1", 0.6, coded_fm=True)
    text = "\n".join(ac.phase2_lines(ph2, e088))
    assert "| H89-O |" in text and "**成り立つ**" in text and "+0.800 / +0.600" in text
    assert "同等の読み" in text and "成り立たない。" in text and "実バイト。FMの混合" in text
    write(ph2, "MO_seed0", 0.05, noise=0.5)                               # tiny and consistent: a small effect
    write(ph2, "MO_seed1", 0.02, noise=0.5)                               # and within the equivalence bound
    text = "\n".join(ac.phase2_lines(ph2, e088))
    assert "**小さな効き目**" in text and "**成り立つ（写すことで足りる）**" in text
    write(ph2, "MO_seed1", -0.02, noise=0.5)                              # seed 1 below 0: 3 fails, still equivalent
    text = "\n".join(ac.phase2_lines(ph2, e088))
    assert "**成り立たない**" in text and "**成り立つ（写すことで足りる）**" in text
    write(ph2, "MO_seed1", 0.3)                                           # one seed's mean >= 0.25: not equivalent
    assert "写すことで足りる" not in "\n".join(ac.phase2_lines(ph2, e088))
    ph1, e084 = tmp_path / "phase1", tmp_path / "e084"
    assert "まだない" in "\n".join(ac.phase1_lines(ph1, e084))
    write(ph1, "MO_seed0", 1.0, key="dev")
    write(e084, "M_seed0_40k", 0.4, key="dev")
    curve = [{"iteration": i, "test_dev_saving": 4.0 + 0.01 * i / 5000} for i in (5000, 10000, 15000, 20000)]
    (ph1 / "MO_seed0" / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in curve) + "\n")
    text = "\n".join(ac.phase1_lines(ph1, e084))
    assert "MO vs FM" in text and "MO vs M（中心を学ぶこと）：+0.6" in text and "+0.010ポイント（0.05未満）" in text


def test_fcgs_codec_framing_roundtrips_and_the_ledger_adds_up():
    """The single-file codec's framing (no GPU): varints, zigzag, sub-stream counts, the container and its ledger."""
    import random

    import gsclab.fcgs_codec as C

    rng = random.Random(3)
    values = [0, 1, 127, 128, 255, 300, 16383, 16384, 2 ** 31, 2 ** 40 + 5] + [rng.randrange(2 ** 20) for _ in range(50)]
    buf = bytearray()
    for v in values:
        C.put_varint(buf, v)
    pos, back = 0, []
    for _ in values:
        v, pos = C.get_varint(bytes(buf), pos)
        back.append(v)
    assert back == values and pos == len(buf)
    assert len(bytes(bytearray([0x7F]))) == 1
    small = bytearray()
    C.put_varint(small, 60)                    # a typical fea sub-stream: one byte where FCGS writes four
    assert len(small) == 1
    assert [C.unzigzag(C.zigzag(v)) for v in (-70000, -2, -1, 0, 1, 2, 70000)] == [-70000, -2, -1, 0, 1, 2, 70000]
    assert C.zigzag(-1) == 1 and C.zigzag(1) == 2
    # a block of 25,000 symbols in sub-streams of 10,000: three counts, then the bytes
    payload = bytes(rng.randrange(256) for _ in range(90))
    packed = C.pack_substreams([40, 30, 20], payload)
    counts, data, end = C.unpack_substreams(packed + b"tail", 0, 25_000, 10_000)
    assert counts == [40, 30, 20] and data == payload and end == len(packed)
    with pytest.raises(AssertionError):
        C.pack_substreams([40, 30], payload)
    # the container: header fields and every part's streams come back; the ledger adds up to the file's length
    parts = [{name: bytes(rng.randrange(256) for _ in range(rng.randrange(0, 400))) for name in C.STREAMS_OF_PART}
             for _ in range(3)]
    mid = bytes(range(8))
    data = C.write_container("FM", mid, 0.0004, 10_000, 8192, parts)
    c = C.read_container(data)
    assert (c["arm"], c["model_id"], c["chunk"], c["chunk_fea"], c["piece"]) == ("FM", mid, 10_000, 10_000, 8192)
    assert C.read_container(C.write_container("FM", mid, 0.0004, 10_000, 2048, parts, 65_536))["chunk_fea"] == 65_536
    assert c["lam"] == 0.0004 and c["parts"] == parts      # exactly: the released checkpoints are named by lambda
    for lam in (0.0001, 0.0002, 0.0008, 0.0016):
        assert C.read_container(C.write_container("F0", mid, lam, 10_000, 8192, []))["lam"] == lam
    # floats are hashed with -0.0 read as 0.0 (the decoder's products are never -0.0); other values still differ
    import torch

    assert C.digest(torch.tensor([-0.0, 1.0])) == C.digest(torch.tensor([0.0, 1.0]))
    assert C.digest(torch.tensor([0.0, 1.0])) != C.digest(torch.tensor([0.0, -1.0]))
    led = C.ledger(data)
    assert led["total"] == len(data) == sum(v for k, v in led.items() if k != "total")
    assert led["fea"] == sum(len(p["fea"]) for p in parts)
    with pytest.raises(AssertionError):
        C.read_container(data + b"x")                # trailing bytes are an error, not ignored
    with pytest.raises(AssertionError):
        C.write_container("FM", mid, 0.0004, 10_000, 8192, [{k: v for k, v in parts[0].items() if k != "geo"}])


def test_fcgs_codec_decodes_in_another_process(tmp_path):
    """F0 on the first 30,000 Gaussians of the first dev scene's first part: encode, decode the file in a new
    process, and every digest (positions, mask, hyperprior and main symbols, colours, geometry) matches."""
    import os
    import subprocess
    import sys

    import torch

    import gsclab.fcgs_codec as C
    import gsclab.fcgs_train as FT

    if not torch.cuda.is_available() or not C.fb.TMC3.exists():
        pytest.skip("needs the GPU and tmc3")
    ply = FT.splits()["dev"][0]
    out = tmp_path / "scene.bin"
    info = C.encode(ply, out, "F0", 0.0004, max_parts=1, rows=30_000)
    assert info["bytes"] == out.stat().st_size == info["ledger"]["total"]
    env = {**os.environ, "PYTHONPATH": str(Path(C.__file__).resolve().parents[1])}
    r = subprocess.run([sys.executable, "-m", "gsclab.fcgs_codec", "decode", str(out), str(tmp_path / "dec.pt")],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    res = C.check(out, tmp_path / "dec.pt")
    assert res["all_equal"] and res["fcgs_equal"], res
    dec = torch.load(tmp_path / "dec.pt")
    assert dec["xyz"].shape == (30_000, 3) and dec["fea"].shape == (30_000, 56)


def test_fcgs_codec_memory_arm_decodes_in_another_process(tmp_path):
    """E084's M (phase 1, seed 0, 40k) on the first 30,000 Gaussians of the first dev scene's first part: the
    decoder rebuilds every candidate from what it has decoded, in a new process; every digest matches."""
    import os
    import subprocess
    import sys

    import torch

    import gsclab.fcgs_codec as C
    import gsclab.fcgs_train as FT

    ckpt = Path(C.__file__).resolve().parents[2] / "outputs/E084/phase1/lmb0.0004/M_seed0_40k/checkpoint.pt"
    if not torch.cuda.is_available() or not C.fb.TMC3.exists() or not ckpt.exists():
        pytest.skip("needs the GPU, tmc3 and E084's M checkpoint")
    ply = FT.splits()["dev"][0]
    out = tmp_path / "scene.bin"
    info = C.encode(ply, out, "E084:M", checkpoint=str(ckpt), max_parts=1, rows=30_000)
    assert info["piece"] == 2048 and info["lam"] == 0.0004
    env = {**os.environ, "PYTHONPATH": str(Path(C.__file__).resolve().parents[1])}
    r = subprocess.run([sys.executable, "-m", "gsclab.fcgs_codec", "decode", str(out), str(tmp_path / "dec.pt"),
                        "--checkpoint", str(ckpt)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    res = C.check(out, tmp_path / "dec.pt")
    assert res["all_equal"] and res["fcgs_equal"], res


@pytest.mark.parametrize("arm,run", [("E085:S", "outputs/E085/_trial/S"), ("E087:W", "outputs/E087/_trial/W"),
                                     ("E087:WP", "outputs/E087/_trial/W"),
                                     ("E086:P", "outputs/E084/phase1/lmb0.0004/M_seed0_40k")])
def test_fcgs_codec_scene_arm_decodes_in_another_process(tmp_path, arm, run):
    """E085's S, E087's W and WP (their trial checkpoints) and E086's P (E084's M) on the first 20,000 Gaussians
    of each of the first dev scene's first 2 parts: part 1's candidates include part 0's rows (S, W, WP), the
    decoder's from its own decoded part 0; WP's and P's weights re-made block by block from the decoded symbols."""
    import os
    import subprocess
    import sys

    import torch

    import gsclab.fcgs_codec as C
    import gsclab.fcgs_train as FT

    ckpt = Path(C.__file__).resolve().parents[2] / run / "checkpoint.pt"
    if not torch.cuda.is_available() or not C.fb.TMC3.exists() or not ckpt.exists():
        pytest.skip("needs the GPU, tmc3 and the trial checkpoint")
    ply = FT.splits()["dev"][0]
    out = tmp_path / "scene.bin"
    info = C.encode(ply, out, arm, checkpoint=str(ckpt), max_parts=2, rows=20_000)
    assert len(info["digests"]) == 2
    env = {**os.environ, "PYTHONPATH": str(Path(C.__file__).resolve().parents[1])}
    r = subprocess.run([sys.executable, "-m", "gsclab.fcgs_codec", "decode", str(out), str(tmp_path / "dec.pt"),
                        "--checkpoint", str(ckpt)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    res = C.check(out, tmp_path / "dec.pt")
    assert res["all_equal"] and res["fcgs_equal"], res


def test_tailer_reads_a_rewritten_file_again_without_repeating_lines(tmp_path):
    """A resumed training replaces metrics.jsonl with its records up to its last save (fcgs_memory_train.Resume)."""
    import os
    path = tmp_path / "metrics.jsonl"
    run = FakeRun()
    tailer = launch.MetricsTailer(path, run)
    lines = [json.dumps({"iteration": i, "loss": i / 10}) + "\n" for i in (100, 200, 300, 400)]
    path.write_text("".join(lines))
    tailer.poll()
    assert [p["iteration"] for p in run.logged] == [100, 200, 300, 400]
    tmp = tmp_path / "metrics.jsonl.tmp"                  # kept up to 200, then the resumed run's 300
    tmp.write_text("".join(lines[:2]) + json.dumps({"iteration": 300, "loss": 0.33}) + "\n")
    os.replace(tmp, path)
    tailer.poll()
    assert [p["iteration"] for p in run.logged] == [100, 200, 300, 400, 300]
    assert run.logged[-1]["train/loss"] == 0.33
    path.write_text(lines[0] + "not json\n")              # shorter: read again; a bad line is skipped
    tailer.poll()
    assert len(run.logged) == 5
    with path.open("a") as f:
        f.write(json.dumps({"iteration": 500, "test_x": 1.0}) + "\n")
    tailer.poll()
    assert run.logged[-1] == {"iteration": 500, "test/test_x": 1.0}


def _resume_case(tmp_path, steps, stop_after=None, every=3):
    """A tiny training under fcgs_memory_train.Resume: the same data per step; stops (as a crash) after
    `stop_after` steps; returns the heads' parameters."""
    import torch
    from gsclab import fcgs_memory_train as T
    cfg = {"arm": "M", "seed": 0, "steps": steps, "lr": 1e-2, "data.model_path": str(tmp_path)}
    torch.manual_seed(0)
    heads = {"fea": torch.nn.Linear(4, 2), "feq": torch.nn.Linear(3, 1)}
    trainable = [p for h in heads.values() for p in h.parameters()]
    optimiser = torch.optim.Adam(trainable, lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=cfg["lr"] * 0.01)
    resume = T.Resume(tmp_path, cfg, every)
    start, before = resume.restore(resume.begin(), heads, optimiser, schedule)
    metrics = (tmp_path / "metrics.jsonl").open("a")
    for step in range(start, steps + 1):
        g = torch.Generator().manual_seed(step)
        loss = sum(h(torch.randn(8, h.in_features, generator=g)).pow(2).mean() for h in heads.values())
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        metrics.write(json.dumps({"iteration": step, "loss": float(loss.detach())}) + "\n")
        metrics.flush()
        if step == stop_after:
            metrics.close()
            return None, start
        resume.save(step, heads, optimiser, schedule, before + step)
    metrics.close()
    resume.done()
    return {f"{s}.{k}": v.clone() for s, h in heads.items() for k, v in h.state_dict().items()}, start


def test_resume_goes_on_from_the_last_save_as_if_never_stopped(tmp_path):
    import torch
    a = tmp_path / "a"
    a.mkdir()
    whole, _ = _resume_case(a, 10)
    assert not (a / "resume.pt").exists()
    b = tmp_path / "b"
    b.mkdir()
    stopped, _ = _resume_case(b, 10, stop_after=8)        # saved after 3 and 6; records up to 8
    assert stopped is None and (b / "resume.pt").exists()
    resumed, start = _resume_case(b, 10)
    assert start == 7
    for k in whole:
        assert torch.equal(whole[k], resumed[k]), k
    lines = [json.loads(x) for x in (b / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in lines] == list(range(1, 11))
    aside = sorted(b.glob("metrics.stopped_6_*.jsonl"))
    assert len(aside) == 1 and len(aside[0].read_text().splitlines()) == 8
    assert [r["step"] for r in json.loads((b / "resumes.json").read_text())] == [6]
    assert not (b / "resume.pt").exists()                 # done() after the end


def test_resume_refuses_another_config_and_sets_aside_an_earlier_attempt(tmp_path):
    from gsclab import fcgs_memory_train as T
    _resume_case(tmp_path, 10, stop_after=4)               # saved after 3
    with pytest.raises(ValueError, match="lr"):
        T.Resume(tmp_path, {"arm": "M", "seed": 0, "steps": 10, "lr": 2e-2,
                            "data.model_path": str(tmp_path)}, 3).begin()
    assert T.Resume(tmp_path, {"arm": "M", "seed": 0, "steps": 10, "lr": 1e-2, "data.model_path": str(tmp_path),
                               "mode": "train"}, 3).begin()["step"] == 3      # CHECKPOINT_FREE keys may differ
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "metrics.jsonl").write_text(json.dumps({"iteration": 100}) + "\n" + '{"iteration": 2')
    assert T.Resume(fresh, {"steps": 10}, 3).begin() is None
    assert (fresh / "metrics.jsonl").read_text() == ""
    assert len(list(fresh.glob("metrics.stopped_0_*.jsonl"))) == 1
    assert T.resume_seed(5, 1) == 5 and T.resume_seed(5, 501) != 5


def test_pinned_batches_fall_back_to_pageable_memory(monkeypatch):
    import torch
    from gsclab import fcgs_memory_train as T

    class Refused:
        def __init__(self, message):
            self.message, self.calls = message, 0

        def pin_memory(self):
            self.calls += 1
            raise RuntimeError(self.message)

    emptied = []
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: emptied.append(1))
    t = Refused("CUDA error: out of memory")
    rows = {"fea": {"x": t}}
    before = T.PIN_REFUSED[0]
    assert T.pinned(rows) is rows and t.calls == 2 and emptied == [1]
    assert T.PIN_REFUSED[0] == before + 1
    with pytest.raises(RuntimeError, match="illegal"):
        T.pinned({"fea": {"x": Refused("CUDA error: an illegal memory access was encountered")}})


def test_lpips_layer_by_layer_gives_the_package_s_bits():
    """gsclab.fcgs_render.lpips_of: LPIPS-VGG with a layer's features let go of before the next layer: the package's own numbers, for pictures of two shapes."""
    import torch

    from gsclab import fcgs_render as fr

    net, generator = fr.lpips_vgg("cpu"), torch.Generator().manual_seed(0)
    with torch.no_grad():
        for shape in ((3, 97, 128), (1, 3, 64, 80)):
            a, b = (torch.rand(shape, generator=generator) for _ in range(2))
            assert torch.equal(fr.lpips_of(net, a, b), net(a, b)), shape
        assert fr.lpips_of(net, a, a).item() == 0


def test_standard_scenes_reference_reproduces_the_paper_s_table1_means():
    """REFERENCE (the 3DGS paper's per-scene Ours-30K, read through a summary) must give table 1's means (read
    verbatim): each per-scene value is rounded to 3 digits and each mean is printed to 2 (PSNR) or 3 digits."""
    from gsclab import standard_scenes as ss

    for dataset, means in ss.TABLE1.items():
        rows = [ss.REFERENCE[s] for s, d in ss.SCENES.items() if d == dataset]
        for k, (printed, tol) in enumerate(zip(means, (0.0055, 0.001, 0.001))):
            mean = sum(r[k] for r in rows) / len(rows)
            assert abs(mean - printed) <= tol, (dataset, k, mean, printed)
    assert len(ss.REFERENCE) == len(ss.SCENES) == 13


def test_standard_scenes_cfg_args_is_parsed_as_text(tmp_path, monkeypatch):
    from gsclab import standard_scenes as ss

    (tmp_path / "bicycle").mkdir()
    (tmp_path / "bicycle" / "cfg_args").write_text(
        "Namespace(data_device='cuda', eval=True, images='images_4', model_path='./eval/bicycle', resolution=-1, "
        "sh_degree=3, source_path='/media/data/m360/bicycle', white_background=False, ratio=0.5, "
        "note='a, (b)=c')\n")
    monkeypatch.setattr(ss, "MODELS", tmp_path)
    cfg = ss.cfg_args("bicycle")
    assert cfg["images"] == "images_4" and cfg["eval"] is True and cfg["resolution"] == -1
    assert cfg["white_background"] is False and cfg["sh_degree"] == 3 and cfg["ratio"] == 0.5
    assert cfg["note"] == "a, (b)=c" and cfg["source_path"] == "/media/data/m360/bicycle"
    assert ss.protocol("bicycle") == {"images": "images_4", "resolution": -1, "eval": True}
    (tmp_path / "bicycle" / "cfg_args").write_text("Namespace(eval=False, images='images_4')")
    with pytest.raises(AssertionError, match="eval"):
        ss.protocol("bicycle")


@pytest.mark.parametrize("scene,images", [("bicycle", "images_4"), ("room", "images_2"), ("truck", "images"),
                                          ("drjohnson", "images")])
def test_standard_scenes_views_match_3dgs_s_reader_with_the_images_folder(scene, images):
    """fcgs_render.views with an images folder: 3DGS's readColmapSceneInfo with --images (names, split, poses, field of
    view and the folder's image size)."""
    import numpy as np

    from gsclab import fcgs_render as fr
    from gsclab import standard_scenes as ss
    from gsclab.fcgs_bridge import fcgs

    folder = ss.scene_dir(scene)
    if not (folder / images).is_dir():
        pytest.skip(f"{folder / images} is not on this machine")
    fcgs()
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras

    infos = readColmapCameras(read_extrinsics_binary(str(folder / "sparse/0/images.bin")),
                              read_intrinsics_binary(str(folder / "sparse/0/cameras.bin")), str(folder / images))
    infos = sorted(infos, key=lambda x: x.image_name)
    want = [c for i, c in enumerate(infos) if i % 8 == 0]
    got = fr.views(folder, "test", images)
    assert [v.name for v in got] == [c.image_name for c in want]
    for v, c in list(zip(got, want))[:: max(1, len(got) // 5)]:
        assert np.allclose(v.R, c.R) and np.allclose(v.T, c.T) and abs(v.fovx - c.FovX) < 1e-12
        assert abs(v.fovy - c.FovY) < 1e-12 and (v.width, v.height) == c.image.size
        assert v.path.parent.name == images


def test_resume_is_off_by_default_and_sets_aside_an_earlier_save(tmp_path):
    """The plan's rule (12-19): registered loops restart a stopped run from step 1; so does a run whose earlier
    attempt left a resume.pt (E085's S seed 0 of 12-20 05:06 writes one)."""
    import torch
    from gsclab import fcgs_memory_train as T

    assert T.RESUME_EVERY == 0
    _resume_case(tmp_path, 10, stop_after=8)               # an attempt with resuming on: saved after 3 and 6
    assert (tmp_path / "resume.pt").exists()
    cfg = {"arm": "M", "seed": 0, "steps": 10, "lr": 1e-2, "data.model_path": str(tmp_path)}
    r = T.Resume(tmp_path, cfg)                            # off
    assert r.begin() is None and not (tmp_path / "resume.pt").exists()
    assert len(list(tmp_path.glob("resume.unused_*.pt"))) == 1
    assert (tmp_path / "metrics.jsonl").read_text() == "" and len(list(tmp_path.glob("metrics.stopped_0_*"))) == 1
    heads = {"fea": torch.nn.Linear(2, 1)}
    opt = torch.optim.Adam(heads["fea"].parameters())
    r.save(3, heads, opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10), 1)
    assert not (tmp_path / "resume.pt").exists()
    assert r.restore(None, heads, opt, None) == (1, 0)


def test_standard_scenes_verdict_applies_h90a_thresholds():
    from gsclab import standard_scenes as ss

    def run(shift):
        return {"standard_scenes": {s: {"psnr": ref[0] + shift.get(s, 0.0), "ssim": ref[1], "lpips": ref[2]}
                                    for s, ref in ss.REFERENCE.items()}}

    assert ss.verdict(run({}))["verdict"] == "reproduced"
    assert ss.verdict(run({"bicycle": -0.099, "train": 0.1}))["verdict"] == "reproduced"
    v = ss.verdict(run({"bicycle": -0.2}))
    assert v["verdict"] == "close" and v["beyond_0.10"] == ["bicycle"] and abs(v["worst_abs_db"] - 0.2) < 1e-9
    assert ss.verdict(run({"playroom": 0.31}))["verdict"] == "not reproduced"
    partial = run({})
    del partial["standard_scenes"]["room"]
    with pytest.raises(AssertionError, match="room"):
        ss.verdict(partial)


def test_fcgs_entropy_quantize_rows_gives_fcgs_quantize_s_values(monkeypatch):
    """prepare's piecewise quantize (2026-12-24, value-neutral): bit for bit the tensor FCGS's quantize gives for the
    whole fn(x) as prepare computed it before (model.quantize(_rows_apply(fn, x), model.Q, True)): several pieces with
    a short last one, exactly one piece, one short piece, no rows, a step other than 1, and values the clamp cuts.
    FCGS's own quantize and clamp on a stand-in (FCGS's constructor needs the GPU), networks of prepare's shapes."""
    import torch

    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_entropy as fe

    fm = fb.fcgs()

    class Model:
        quantize = fm.FCGS.quantize
        clamp = fm.FCGS.clamp

    model = Model()
    torch.manual_seed(0)
    enc = torch.nn.Sequential(torch.nn.Linear(56, 256), torch.nn.LeakyReLU(), torch.nn.Linear(256, 256))
    hyp = torch.nn.Sequential(torch.nn.Linear(256, 64), torch.nn.LeakyReLU(), torch.nn.Linear(64, 64))
    monkeypatch.setattr(fe, "NET_CHUNK", 7)
    gen = torch.Generator().manual_seed(3)
    cut = 0
    for q in (1, 0.37):
        model.Q = q
        for n in (0, 5, 7, 50):
            x56 = torch.randn(n, 56, generator=gen) * 3
            x256 = torch.randn(n, 256, generator=gen)
            cases = ((enc, x56), (hyp, x256), (lambda t: enc(t) * 1e5 + (t[:, :1] > 1) * 4e4, x56))
            for fn, x in cases:
                with torch.no_grad():
                    ref = model.quantize(fe._rows_apply(fn, x), model.Q, True)
                    got = fe._quantize_rows(model, fn, x)
                    raw = torch.round(fe._rows_apply(fn, x) / model.Q) * model.Q
                assert got.shape == ref.shape and got.dtype == ref.dtype
                assert torch.equal(got, ref), (q, n)
                cut += int(not torch.equal(raw, ref))
    assert cut >= 2                                         # the clamp did cut values (pieces and one pass)


class _Stopped(Exception):
    """Stands for a reboot in the middle of an evaluation."""


class _Rows:
    """Stands for a scene's tensors in the evaluations' loops (any slice, any device): the scene's id and the part."""

    def __init__(self, sid, k=None):
        self.sid, self.k = sid, k

    def __getitem__(self, k):
        return _Rows(self.sid, k if isinstance(k, int) else self.k)

    def cuda(self):
        return self


def _kept_scenes(tmp_path, count=5):
    plys = []
    for i in range(count):
        ply = tmp_path / "scenes" / f"{i:064x}" / "a" / "b" / "point_cloud.ply"
        ply.parent.mkdir(parents=True, exist_ok=True)
        ply.write_bytes(b"x" * (10 + i))
        plys.append(ply)
    return plys


EVALUATIONS = ("fcgs_train_heldout", "fcgs_token_train", "fcgs_memory_heldout", "fcgs_neighbor_context",
               "fcgs_center_offset", "fcgs_posterior", "fcgs_geo_heldout", "fcgs_geo_heldout_fm", "fcgs_scene_memory",
               "fcgs_window_memory")


def _evaluation(name, monkeypatch, scenes, state):
    """The held-out evaluation `name` as its module runs it, on made-up per-part numbers (floats that need all their
    digits; E077's also drawn from the part's generator); state["calls"] lists the parts measured, and the part
    state["stop"] raises."""
    import hashlib

    from gsclab import fcgs_counted_bits as CB
    from gsclab import fcgs_geo_heldout as GH
    from gsclab import fcgs_geo_train as G
    from gsclab import fcgs_memory_heldout as MH
    from gsclab import fcgs_memory_train as T
    from gsclab import fcgs_posterior as PO
    from gsclab import fcgs_scene_memory as SM
    from gsclab import fcgs_token_train as TT
    from gsclab import fcgs_train as F
    from gsclab import fcgs_train_heldout as FH
    from gsclab import fcgs_window_memory as WM

    streams = ("fea", "feq", "geo")

    def number(*key):
        return int(hashlib.sha256(repr(key).encode()).hexdigest()[:12], 16)

    def measured(sid, k):
        state["calls"].append((sid, k))
        if (sid, k) == state["stop"]:
            raise _Stopped

    def part(sid, k, keys, extra=0.0):
        measured(sid, k)
        out = {s: {key: number(sid, k, s, key) % 10 ** 6 if key in ("rows", "coded", "coded_m")
                   else number(sid, k, s, key) / 7.0 + extra for key in keys} for s in streams}
        return {**out, "gaussians": 10 + k, "peak_gib": number(sid, k) % 1000 / 1000}

    def scene(ply):
        return {k: part(F.scene_id(ply), k, ("fm", "M", "MS", "coded")) for k in range(2)}

    def fake_token_part(model, extras, xyz, fea, k, generator, coded, steps, rows):
        import torch
        out = part(xyz.sid, k, ("ideal", "rows", "token_bits", "coded"), torch.rand(1, generator=generator).item())
        return {**out, **{s: {**out[s], "token": [k, 1, -2]} for s in streams}}

    ideal = ("ideal", "fm", "rows", "coded")
    monkeypatch.setattr(F, "parts_of", lambda ply, device="cuda": (_Rows(F.scene_id(ply)), _Rows(F.scene_id(ply)), 2))
    for module in (T, TT, G):
        monkeypatch.setattr(module, "parts_of", F.parts_of)
    monkeypatch.setattr(F, "part_bits", lambda model, extras, xyz, fea, k, coded, side: part(xyz.sid, k, ideal))
    monkeypatch.setattr(T, "part_bits", lambda model, extras, heads, xyz, fea, k, arm, cfg, key, coded, peaks:
                        part(xyz.sid, k, ideal))
    monkeypatch.setattr(T, "trained_heads", lambda cfg: (None, {}, {}))
    monkeypatch.setattr(PO, "part_bits", lambda T, model, extras, heads, xyz, fea, k, cfg, key, plan, coded:
                        part(xyz.sid, k, ideal + ("m", "coded_m")))
    monkeypatch.setattr(PO, "plan_of", lambda cfg: {})
    monkeypatch.setattr(PO, "plan_record", lambda plan: {})
    monkeypatch.setattr(TT, "part_eval", fake_token_part)
    monkeypatch.setattr(G, "part_rows", lambda xyz, k: k)
    monkeypatch.setattr(G, "prepare", lambda model, xyz, fea: xyz)
    monkeypatch.setattr(G, "geo_bits", lambda model, p, extra, g, coded: part(p.sid, p.k, ideal)["geo"])
    monkeypatch.setattr(G, "arm_spec", lambda cfg: (None, None, False))

    def counted(model, p, stream, extra, g):
        if stream == "fea" or name == "fcgs_geo_heldout":              # a part's first stream
            measured(p["sid"], p["k"])
        return {key: number(p["sid"], p["k"], stream, key) / (7.0 if key == "ideal" else 1) for key in ("ideal", "rows", "coded")}

    monkeypatch.setattr(CB, "prepare", lambda model, xyz, fea: {"sid": xyz.sid, "k": xyz.k, "n": 10 + xyz.k})
    monkeypatch.setattr(CB, "stream_bits", counted)
    for module in (F, FH, TT, G):
        monkeypatch.setattr(module, "trained", lambda cfg: (None, {}))
    for module in (FH, TT, GH, PO):
        monkeypatch.setattr(module, "scene_list", lambda cfg: scenes)
    monkeypatch.setattr(MH, "scenes_of", lambda cfg: ("set", scenes))
    for module, bits in ((SM, "scene_bits"), (WM, "scene_bits_window")):
        monkeypatch.setattr(module, "scenes_of", lambda name: scenes)
        monkeypatch.setattr(module, bits, lambda model, extras, variants, ply, cfg, **kw: scene(ply))
    monkeypatch.setattr(SM, "loaded_heads", lambda cfg: (None, {}, {}))
    monkeypatch.setattr(WM, "loaded_variants", lambda cfg: (None, {}, {}))
    if name in ("fcgs_neighbor_context", "fcgs_center_offset"):
        import importlib

        from gsclab import dl3dv_gs_heldout_late as late

        monkeypatch.setattr(late, "plys", lambda name: scenes)
        monkeypatch.setattr(T, "heads_of", T.heads_of)      # importing these two replaces it: put back afterwards
        return importlib.import_module(f"gsclab.{name}").heldout
    return {"fcgs_train_heldout": FH.run, "fcgs_token_train": TT.evaluate_mode, "fcgs_memory_heldout": MH.heldout,
            "fcgs_posterior": PO.run_evaluate, "fcgs_geo_heldout": GH.heldout, "fcgs_geo_heldout_fm": GH.heldout_fm,
            "fcgs_scene_memory": SM.evaluate_run, "fcgs_window_memory": WM.evaluate_run}[name]


def _evaluation_config(tmp_path, out):
    checkpoint = tmp_path / "checkpoint.pt"
    if not checkpoint.exists():
        checkpoint.write_bytes(b"weights")
    return {"data.model_path": str(out), "arm": "FMpT", "lam": 0.0016, "seed": 1, "checkpoint": str(checkpoint),
            "scene_set": "a set", "scenes": "a set", "coded": True, "fit_steps": 3, "fit_rows": 4, "threads": 1,
            "sub_stages": 4, "candidates": 64}


@pytest.mark.parametrize("name", EVALUATIONS)
def test_a_stopped_evaluation_goes_on_from_its_next_scene_with_the_same_numbers(name, monkeypatch, tmp_path):
    """gsclab.scene_store in every held-out evaluation: stopped in the middle of its third scene (and of a line of
    its store), an evaluation run again measures the third scene from its first part on, not the first two, and its
    results.json is an uninterrupted run's to the letter (but the count of kept scenes)."""
    scenes = _kept_scenes(tmp_path)
    ids = [p.parents[2].name for p in scenes]
    state = {"calls": [], "stop": None}
    evaluation = _evaluation(name, monkeypatch, scenes, state)
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    whole.mkdir(), cut.mkdir()
    reference = evaluation(_evaluation_config(tmp_path, whole))
    assert state["calls"] == [(sid, k) for sid in ids for k in range(2)]
    assert reference.pop("scenes_kept_from_earlier_attempts") == 0

    state.update(calls=[], stop=(ids[2], 1))
    with pytest.raises(_Stopped):
        evaluation(_evaluation_config(tmp_path, cut))
    store = cut / "scenes.jsonl"
    assert len(store.read_text().splitlines()) == 2
    with open(store, "ab") as f:                          # the line a stop cut while it was written
        f.write(store.read_bytes().splitlines()[0][:200])

    state.update(calls=[], stop=None)
    resumed = evaluation(_evaluation_config(tmp_path, cut))
    assert state["calls"] == [(sid, k) for sid in ids[2:] for k in range(2)]
    assert resumed.pop("scenes_kept_from_earlier_attempts") == 2
    assert json.dumps(resumed, indent=1) == json.dumps(reference, indent=1)
    assert [json.loads(line)["scene"] for line in store.read_text().splitlines()] == ids

    state.update(calls=[])
    again = evaluation(_evaluation_config(tmp_path, cut))    # stopped after its last scene: nothing is measured again
    assert state["calls"] == [] and again.pop("scenes_kept_from_earlier_attempts") == 5
    assert json.dumps(again, indent=1) == json.dumps(reference, indent=1)


def test_scene_store_never_mixes_settings_weights_scenes_or_code(monkeypatch, tmp_path, capsys):
    """Records of an earlier attempt are used only if the config (but the output folder), the scenes' list, the
    weights' content and the loaded code are the same; otherwise they are set aside, and the reason is printed."""
    from gsclab import scene_store as ss

    scenes = _kept_scenes(tmp_path)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"1")
    code = {"src/gsclab/x.py": "a"}
    monkeypatch.setattr(ss, "loaded_modules", lambda: dict(code))
    cfg = {"data.model_path": "here", "arm": "M", "lam": 0.0004}

    def fresh(folder):
        out = tmp_path / folder
        out.mkdir()
        ss.SceneStore(out, cfg, scenes, [weights]).keep(scenes[0], {"v": 0.1 + 0.2, "parts": {0: 1}})
        return out

    out = fresh("same")
    store = ss.SceneStore(out, {**cfg, "data.model_path": "there"}, scenes, [weights])
    assert store.reused == 1 and store.has(scenes[0]) and not store.has(scenes[1])
    assert store.records[scenes[0].parents[2].name] == {"v": 0.1 + 0.2, "parts": {"0": 1}}

    def set_aside(folder, reason, cfg2=cfg, scenes2=scenes):
        out = fresh(folder)
        yield out
        capsys.readouterr()
        store = ss.SceneStore(out, cfg2, scenes2, [weights])
        assert store.reused == 0 and not store.has(scenes[0]) and not (out / ss.NAME).exists()
        assert len(list(out.glob("scenes.unused_*.jsonl"))) == 1
        assert f"differ in {reason}:" in capsys.readouterr().out
        yield None

    for folder, reason, kw in (("config", "config", {"cfg2": {**cfg, "lam": 0.0001}}),
                               ("order", "scenes", {"scenes2": scenes[::-1]})):
        list(set_aside(folder, reason, **kw))
    steps = set_aside("weights", "weights")
    next(steps)
    weights.write_bytes(b"2")
    next(steps)
    steps = set_aside("code", "code")
    next(steps)
    code["src/gsclab/x.py"] = "b"
    next(steps)
    steps = set_aside("size", "scenes")
    next(steps)
    scenes[3].write_bytes(b"another")
    next(steps)


def test_scene_store_names_the_code_an_evaluation_loaded():
    from gsclab import fcgs_scene_memory, scene_store  # noqa: F401  (loads FCGS's modules too)

    names = scene_store.loaded_modules()
    assert {"src/gsclab/fcgs_scene_memory.py", "src/gsclab/fcgs_entropy.py"} <= set(names)
    assert "src/gsclab/scene_store.py" not in names and all(len(v) == 64 for v in names.values())


# ---------------------------------------------------------------- going on with a stopped training (gsclab.exact_resume)

def _geo_training(monkeypatch, state):
    """E074's trainer (gsclab.fcgs_geo_train.run) on the CPU with made-up scenes and small networks; its bits also draw
    from the global generator. state["steps"] lists the steps trained; the step state["stop"] raises, and so does the
    last evaluation if state["stop"] is "evaluation"."""
    import hashlib

    import torch
    from torch import nn

    from gsclab import exact_resume
    from gsclab import fcgs_geo_train as G
    from gsclab.scene_store import digest

    # the identity without reading every loaded module (test_scene_store_never_mixes_... has the real one)
    monkeypatch.setattr(exact_resume, "identity", lambda cfg, scenes: {
        "config": digest(json.dumps({k: v for k, v in cfg.items() if k != "data.model_path"}, sort_keys=True)),
        "code": "this"})
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    scenes = [Path(f"/scenes/s{i:02d}/point_cloud/iteration_1/point_cloud.ply") for i in range(12)]
    monkeypatch.setattr(G, "splits", lambda: {"train": scenes[2:], "dev": scenes[:2]})
    monkeypatch.setattr(G.fb, "STEP", 40)

    def parts_of(ply, device):
        seed = int(hashlib.sha256((str(ply) + state.get("files", "")).encode()).hexdigest()[:8], 16)
        g = torch.Generator().manual_seed(seed)
        n = 30 + seed % 120
        return torch.randn(n, 3, generator=g), torch.randn(n, 5, generator=g), -(-n // 40)

    def prepare(model, xyz, fea):
        torch.manual_seed(1)                                             # as FCGS's order of a part's Gaussians
        order = torch.randperm(len(xyz))
        return {"xyz": xyz[order], "fea": fea[order]}

    class Grids:
        def __init__(self, model, p, stream):
            self.xyz, self.n = p["xyz"], len(p["xyz"])

        def context(self, rows):
            return torch.sin(self.xyz[rows])

    class Net(nn.Module):
        def __init__(self, seed):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.context_analyzer_geo, self.Decoder_geo_hyp, self.fixed = nn.Linear(3, 2), nn.Linear(5, 2), nn.Linear(2, 2)
            self.read = nn.Linear(3, 2)
            with torch.no_grad():
                for p in self.parameters():
                    p.copy_(torch.randn(p.shape, generator=g))

    def bits(model, stream, r, extra):
        step = state["steps"][-1] + 1 if state["steps"] else 1
        if step == state["stop"]:
            raise _Stopped
        state["steps"].append(step)
        out = model.context_analyzer_geo(r["ctx"]) * model.Decoder_geo_hyp(r["x"]) + extra.read(r["ctx"])
        return ((out - r["x"][:, :2]) ** 2).sum(1) + 0.01 * torch.rand(len(out))

    def evaluate(model, extra, scenes, use_geometry, threads, first_part_only=False, **_):
        if not first_part_only and state["stop"] == "evaluation":
            raise _Stopped
        total = sum(float(p.detach().double().sum()) for p in [*model.parameters(), *extra.parameters()])
        return {G.scene_id(p): {"geo": {"ideal": total + i}} for i, p in enumerate(scenes)}

    monkeypatch.setattr(G, "parts_of", parts_of)
    monkeypatch.setattr(G, "part_geometry", lambda xyz, threads: xyz * 2)
    monkeypatch.setattr(G, "prepare", prepare)
    monkeypatch.setattr(G, "Grids", Grids)
    monkeypatch.setattr(G, "geo_rows", lambda p, grids, rows, ctx, g: {
        "ctx": ctx, "x": p["fea"][rows], "q": p["fea"][rows] * 0 + 1, "g": g[rows]})
    monkeypatch.setattr(G.fb, "codec", lambda lam: Net(int(1e6 * lam)))
    monkeypatch.setattr(G, "make_extra", lambda cfg: Net(100 + cfg["seed"]))
    monkeypatch.setattr(G, "parameter_counts", lambda extra: {})
    monkeypatch.setattr(G, "row_bits", bits)
    monkeypatch.setattr(G, "evaluate", evaluate)
    cfg = {"arm": "G3e", "lam": 0.0004, "seed": 1, "steps": 100, "batch": 32, "lr": 0.01, "clip": 1.0, "buffer_parts": 4,
           "keep": 0.5, "refresh_every": 7, "log_every": 5, "dev_every": 30, "dev_scenes": 1, "final_eval": True,
           "threads": 1}

    def run(out, stop=None, **more):
        state.update(stop=stop, steps=[] if stop != "keep" else state["steps"])
        out.mkdir(parents=True, exist_ok=True)
        saved = out / "resume.pt"
        if saved.exists() and not more.get("fresh"):
            state["steps"] = [torch.load(saved, weights_only=False)["step"]]        # the step count goes on
        try:
            return G.run({**cfg, "data.model_path": str(out), **{k: v for k, v in more.items() if k != "fresh"}})
        except _Stopped:
            return None

    return run


def _same_training(a, b):
    """The checkpoints' weights bit for bit, and every record of metrics.jsonl but its seconds."""
    import torch

    x, y = (torch.load(p / "checkpoint.pt", weights_only=False) for p in (a, b))
    flat = lambda s: {**{f"{n}.{k}": v for n, d in s["fcgs"].items() for k, v in d.items()}, **s["extra"]}
    x, y = flat(x), flat(y)
    lines = [[{k: v for k, v in json.loads(line).items() if k != "seconds"}
              for line in (p / "metrics.jsonl").read_text().splitlines()] for p in (a, b)]
    return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x) and lines[0] == lines[1] and len(lines[0]) == 24


def test_a_stopped_geo_training_goes_on_with_the_same_bits(tmp_path, monkeypatch):
    from gsclab import fcgs_geo_train as G

    monkeypatch.setattr(G.ExactResume.__init__, "__defaults__", (20,))                 # a save every 20 steps
    state = {}
    run = _geo_training(monkeypatch, state)
    whole = run(tmp_path / "whole")
    assert state["steps"] == list(range(1, 101)) and "earlier_attempt" not in whole
    assert not (tmp_path / "whole" / "resume.pt").exists()
    # stopped before the first save: from step 1, and its records repeat
    out = tmp_path / "early"
    assert run(out, stop=18) is None and not (out / "resume.pt").exists()
    r = run(out)
    assert state["steps"] == list(range(1, 101)) and r["dev"] == whole["dev"]
    assert r["earlier_attempt"] == {"resumed_after_step": 0, "records_compared": 3, "records_unequal": []}
    assert _same_training(out, tmp_path / "whole")
    # stopped twice: from the last save each time (40, then 80), the records after it repeated
    out = tmp_path / "twice"
    assert run(out, stop=58) is None and run(out, stop=93) is None
    assert state["steps"] == list(range(40, 93))
    with open(out / "metrics.jsonl", "a") as f:
        f.write('{"iteration": 95, "bits_g')                             # a line the stop cut
    r = run(out)
    assert state["steps"] == list(range(80, 101)) and r["dev"] == whole["dev"] and not (out / "resume.pt").exists()
    assert r["earlier_attempt"] == {"resumed_after_step": 80, "records_compared": 3, "records_unequal": []}      # 85, 90, 90's dev
    assert _same_training(out, tmp_path / "whole")
    assert len(list(out.glob("metrics.stopped_*"))) == 2
    # stopped in the last evaluation: no step is trained again
    out = tmp_path / "evaluation"
    assert run(out, stop="evaluation") is None and (out / "checkpoint.pt").exists()
    r = run(out)
    assert state["steps"] == [] and r["dev"] == whole["dev"] and _same_training(out, tmp_path / "whole")


def test_a_geo_training_that_cannot_go_on_exactly_starts_from_step_1(tmp_path, monkeypatch):
    import torch

    from gsclab import fcgs_geo_train as G
    from gsclab.exact_resume import NotExact, digest_of

    monkeypatch.setattr(G.ExactResume.__init__, "__defaults__", (20,))
    state = {}
    run = _geo_training(monkeypatch, state)
    run(tmp_path / "whole")

    def stopped(name):
        out = tmp_path / name
        assert run(out, stop=58) is None and (out / "resume.pt").exists()
        return out

    # another setting, a damaged file, other code: set aside before anything is trained
    for name in ("setting", "damaged", "code"):
        out, more = stopped(name), {}
        if name == "setting":
            more = {"threads": 2}
        elif name == "damaged":
            (out / "resume.pt").write_bytes((out / "resume.pt").read_bytes()[:500])
        else:
            saved = torch.load(out / "resume.pt", weights_only=False)
            saved["key"]["code"] = "0" * 64
            torch.save(saved, out / "resume.pt")
        r = run(out, fresh=True, **more)
        assert state["steps"] == list(range(1, 101)) and len(list(out.glob("resume.unused_*"))) == 1
        assert r["earlier_attempt"] == {"resumed_after_step": 0, "records_compared": 12, "records_unequal": []}, name
        assert _same_training(out, tmp_path / "whole")
    # a record or a part that does not come out the same: the attempt ends, the next one starts from step 1
    for name in ("record", "part"):
        out = stopped(name)
        if name == "record":
            lines = (out / "metrics.jsonl").read_text().splitlines()
            last = json.loads(lines[-1])
            assert last["iteration"] == 55
            last["bits_geo"] *= 1 + 1e-9
            (out / "metrics.jsonl").write_text("\n".join([*lines[:-1], json.dumps(last)]) + "\n")
        else:
            state["files"] = "changed"
        with pytest.raises(NotExact):
            run(out)
        state.pop("files", None)
        assert not (out / "resume.pt").exists()
        r = run(out)
        assert state["steps"] == list(range(1, 101)) and r["earlier_attempt"]["resumed_after_step"] == 0
        assert _same_training(out, tmp_path / "whole")
    a = {"x": torch.tensor([0.0, 1.0]), "n": 3}
    assert digest_of(a) == digest_of({"n": 3, "x": torch.tensor([0.0, 1.0])})
    assert len({digest_of(b) for b in (a, {**a, "n": 4}, {**a, "x": torch.tensor([-0.0, 1.0])},
                                       {**a, "x": torch.tensor([[0.0, 1.0]])}, {**a, "x": torch.tensor([0, 1])})}) == 5


# ---------------------------------------------------------------- E091: the memory that keeps the predictions

def _error_memory_rows(stream, seed=4, n=900):
    """A made-up part's rows of stages 1-3 with their candidates, FM's components and the predictions kept at the rows before."""
    import numpy as np
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_dict import SIZES
    from gsclab.fcgs_memory import MemoryHead, Positions

    g = torch.Generator().manual_seed(seed)
    channels, cum = SIZES[stream][2], [0, 150, 300, 600, n]
    pos = Positions(torch.rand(n, 3, generator=g), cum)
    q = torch.ones(channels) if stream == "fea" else torch.rand(channels, generator=g) + 0.5
    sym = torch.randint(-5, 5, (n, channels), generator=g).float()
    head = MemoryHead(stream, "memory", seed=7)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
        head.logit_head[-1].bias.fill_(0.5)
    rows = np.arange(150, n)
    k = len(rows)
    comps = [(sym[rows] * q + torch.randn(k, channels, generator=g) * q, (torch.rand(k, channels, generator=g) + 0.3) * q,
              torch.randn(k, channels, generator=g)) for _ in range(3 if stream == "geo" else 4)]
    ys = [torch.randn(k, 512, generator=g) for _ in EM.channel_groups(stream)]
    col = EM.Columns(stream)
    live = len(col.live)
    kept = EM.Kept(600, live, "cpu")
    kept.write(slice(0, 600), slice(None), sym[:600][:, col.live], sym[:600][:, col.live] + torch.randn(600, live, generator=g),
               0.3 * torch.randn(600, live, generator=g))
    found = pos.near(rows, 64)
    return {"g": g, "q": q, "x_all": sym * q, "x": sym[rows][:, col.live], "rows": rows, "head": head, "comps": comps, "ys": ys,
            "col": col, "kept": kept, "found": found, "offsets": pos.offsets(rows, found)}


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_error_memory_reads_m_s_own_outputs_and_starts_as_m(stream):
    """The features carry M's outputs exactly and FM's and M's bits; a reader starts as M but for its averaged kernels (it is
    M exactly without them), its probabilities sum to 1, and what group j's mixture reads is known when group j is
    coded: nothing of the later groups' predictions, for the arm that keeps the candidates' predictions and for its control."""
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_memory import candidate_features, group_bits, group_slices

    d = _error_memory_rows(stream)
    f, mem = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    with torch.no_grad():
        ref = d["head"](d["ys"], candidate_features(d["x_all"], d["q"], d["found"], d["offsets"], "cpu"), d["q"])
    assert all(torch.equal(a, b) for x, y in zip(ref, mem) for a, b in zip(x, y))
    f, x, col = EM.unpack(EM.pack(f), "cpu"), d["x"], d["col"]
    m_live = torch.zeros_like(x)
    for j, c in enumerate(group_slices(stream)):
        sub = [tuple(t[:, c].double() for t in comp) for comp in d["comps"]]
        xg, qg = d["x_all"][d["rows"]][:, c].double(), d["q"][c].expand(len(d["rows"]), -1).double()
        for mm, memory in ((None, False), (tuple(t.double() for t in mem[j]), True)):
            want = group_bits(xg, qg, sub, mm)[:, col.own[j]]
            got = EM.mixture_bits(x[:, col.here[j]], *EM.model_mixture(f, j, col, memory))
            assert (want - got).abs().max() < 2e-4
        m_live[:, col.here[j]] = got
    last = len(col.here) - 1
    for form in EM.FORMS:
        for own in (True, False):
            r = EM.Reader(stream, form, own, seed=1)
            with torch.no_grad():
                assert (r.bits(f, x) - m_live).max() < 0.33                   # up to 5 averaged kernels, 20 % of the memory
                r.bias[:, r.O - r.U:] = -40.0
                assert (r.bits(f, x) - m_live).abs().max() < 1e-4
                r.bias[:, r.O - r.U:] = -1.0
                for p in r.parameters():
                    p.add_(0.05 * torch.randn(p.shape, generator=d["g"]))
                if last:
                    z = {k: f[k].clone() for k in f}
                    for key in ("m", "ls", "lw", "A", "h"):
                        z[key][:, col.here[last]] = 0.7
                    for key in ("y", "stats", "lw_all", "logw"):
                        z[key][:, last] = -0.3
                    for j in range(last):
                        assert all(torch.equal(a, b) for a, b in zip(r(f, j), r(z, j)))
                    assert not torch.equal(r(f, last)[0], r(z, last)[0])
                whole = r(f)
                assert torch.allclose(whole[2].sum(-1), torch.ones(()), atol=1e-5) and (whole[1] > 0).all()
                for j, here in enumerate(col.here):                          # a group on its own, as the decoder asks
                    assert all(torch.allclose(a, b[:, here], rtol=1e-4, atol=1e-4) for a, b in zip(r(f, j), whole))
            r.bits(f, x).sum().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in r.parameters())


def test_fcgs_error_memory_arms_differ_only_in_whose_prediction_is_subtracted():
    """E and its control V hold the same parameters; V does not read the kept predictions, and gives E's mixture when the
    prediction kept at every candidate is the row's own (rounded to fp16, as the memory keeps it)."""
    import torch

    from gsclab import fcgs_error_memory as EM

    d = _error_memory_rows("geo", seed=9)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f = EM.unpack(EM.pack(f), "cpu")
    mu, ls = EM.moments(f["m"], f["ls"], f["lw"])
    same = {**f, "e": f["v"] - mu[:, None], "lk": ls[:, None].expand_as(f["v"])}
    for form in EM.FORMS:
        e, v = EM.Reader("geo", form, True, seed=3), EM.Reader("geo", form, False, seed=3)
        with torch.no_grad():
            for p in e.parameters():
                p.add_(0.1 * torch.randn(p.shape, generator=d["g"]))
        v.load_state_dict(e.state_dict())
        with torch.no_grad():
            assert torch.equal(v.bits(f, d["x"]), v.bits({**f, "e": f["e"] + 1, "lk": f["lk"] - 1}, d["x"]))
            assert not torch.allclose(e.bits(f, d["x"]), v.bits(f, d["x"]))
            assert torch.allclose(e.bits(same, d["x"]), v.bits(f, d["x"]), atol=2e-4)


def test_fcgs_error_memory_constants_are_hand_probe_11_s_forms():
    """The const form with hand probe 11's numbers gives the bits of its form ALL (scripts/analysis/hand_probes/E084/)."""
    import importlib.util

    import torch

    from gsclab import fcgs_error_memory as EM

    path = ROOT / "scripts" / "analysis" / "hand_probes" / "E084" / "e084_error_memory_probe.py"
    spec = importlib.util.spec_from_file_location("probe_11", path)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    for stream in ("geo", "feq"):
        d = _error_memory_rows(stream, seed=11)
        f, _ = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
        f, r = EM.unpack(EM.pack(f), "cpu"), EM.Reader(stream, "const", True)
        z = f["e"] * torch.exp(-f["lk"])
        l_all = torch.log(((z ** 2).clamp(max=36)[:, :16].mean(-1).mean(1) + 0.05) / 1.05)
        for j, here in enumerate(d["col"].here):
            c = d["x"][:, here].shape[1]
            pr = {k: 0.2 * torch.randn(c, generator=d["g"]) + P.START.get(k, 0.0) for k in P.NAMES["ALL"]}
            with torch.no_grad():
                for name, key, start in (("b", "b0", 0), ("c", "c0", 0), ("a", "a0", 0), ("rho", "rho", 1), ("kap", "kap", 1),
                                         ("tau", "tau", 0), ("d", "d0", 0), ("ks", "ks", 0)):
                    r.bias[here, r.names.index(name)] = pr[key] - start
                r.bias[here, len(r.names)], r.bias[here, r.O - 1] = pr["del"], pr["u0"]                # range M, the kernel
                for o, (one, every) in enumerate((("b1", "b2"), ("c1", "c2"), ("a1", "a2"))):
                    r.lin[here, o, 0], r.lin[here, o, -2] = pr[one], pr[every]                          # l_M, l_all
                got = EM.mixture_bits(d["x"][:, here], *r(f, j))
                top = f["top"][:, j][..., None].expand(-1, -1, c)
                v, e, lk = (torch.gather(f[k][:, :, here], 1, top) for k in ("v", "e", "lk"))
                o = {"x": d["x"][:, here], "m": f["m"][:, here], "ls": f["ls"][:, here], "lw": f["lw"][:, here], "v": v, "mu_k": v - e,
                     "ls_k": lk, "logw": f["logw"][:, j], "A": f["A"][:, here], "h": f["h"][:, here], "l_all": l_all}
                o["mu_p"], o["ls_p"] = P.moments(o["m"], o["ls"], o["lw"])
                assert (P.form_bits(o, "M", "ALL", pr, None) - got).abs().mean() < 1e-3


def test_fcgs_error_train_rows_batches_and_coder_lists(tmp_path):
    """A training scene's part and rows follow from the seed and the scene; the buffer's scenes at a step from the seed and the
    step alone; a group's coder lists are M's on the channels that never move and the reader's on the others."""
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_error_train as ET
    from gsclab.fcgs_memory import group_slices
    from gsclab.fcgs_memory_train import mixture_lists

    parts = [ET.draw_of(0, f"scene{i}", 3)[0] for i in range(60)]
    assert set(parts) == {0, 1, 2} and parts == [ET.draw_of(0, f"scene{i}", 3)[0] for i in range(60)]
    assert parts != [ET.draw_of(1, f"scene{i}", 3)[0] for i in range(60)]
    files = []
    for i in range(5):
        files.append(tmp_path / f"{i}.pt")
        torch.save({s: {"f": {"a": torch.full((40, 2), float(i))}, "x": torch.arange(40)[:, None].expand(40, 3)} for s in ET.STREAMS}, files[-1])

    def seen(seed, first=0, ahead=False):
        """The batches of steps first..19, asked one by one or assembled ahead by the thread."""
        buffer = ET.RowBuffer(files, 2, 3, seed, first)
        if ahead:
            buffer.start(20, 8)
        out = [buffer.next() if ahead else buffer.batch(step, 8) for step in range(first, 20)]
        buffer.close()
        assert not buffer.thread.is_alive() and (buffer.batcher is None or not buffer.batcher.is_alive())
        return out

    def same(p, q):
        return len(p) == len(q) and all(x[s].keys() == y[s].keys() and all(torch.equal(x[s][k], y[s][k]) for k in x[s])
                                        for x, y in zip(p, q) for s in ET.STREAMS)

    a = seen(1)
    assert same(a, seen(1)) and same(a, seen(1, ahead=True)) and not same(a, seen(2))
    assert same(a[7:], seen(1, first=7, ahead=True)) and same(a[9:], seen(1, first=9))        # as a resumed training asks
    failing = ET.RowBuffer(files, 2, 3, 1)                           # a failure in the thread reaches the main one
    failing.batch = None
    failing.start(20, 8)
    with pytest.raises(RuntimeError, match="the row reader failed"):
        failing.next()
    failing.close()
    scenes = [sorted(set(x["geo"]["a"][:, 0].tolist())) for x in a]
    assert all(len(v) == 2 for v in scenes) and scenes[0] == scenes[2] != scenes[3]
    d = _error_memory_rows("fea", seed=3)
    f, mem = EM.features("fea", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, col = ET.rounded(f), d["col"]
    assert all(torch.equal(v, EM.unpack(EM.pack(f), "cpu")[k]) for k, v in f.items())
    r = EM.Reader("fea", "att", True, seed=2)
    n = len(d["rows"])
    for j, c in enumerate(group_slices("fea")):
        sub = [tuple(t[:, c] for t in comp) for comp in d["comps"]]
        got = r(f, j)
        qg = d["q"][c].expand(n, -1)
        lists = ET.group_lists(col, j, qg, sub, mem[j], got)
        ref = mixture_lists(sub, mem[j])
        still = torch.ones(64, dtype=torch.bool)
        still[col.own[j]] = False
        assert len(lists[0]) == got[0].shape[-1] and torch.allclose(sum(lists[2]), torch.ones(()), atol=1e-5)
        for t in range(3):
            for k in range(len(ref[0])):
                assert torch.equal(lists[t][k].view(n, 64)[:, still], ref[t][k].view(n, 64)[:, still])
            assert torch.equal(torch.stack([v.view(n, 64)[:, col.own[j]] for v in lists[t]], -1), got[t])
        assert all((v.view(n, 64)[:, still] == 0).all() for v in lists[2][len(ref[0]):])


def test_fcgs_lean_grids_are_fcgs_own_to_the_bit(monkeypatch):
    """LeanGrids hands FCGS's kernel what fcgs_entropy.Grids hands it, stream by stream and stage by stage, and makes of its whole numbers the grids
    that FCGS's _grid_creater makes (a stand-in for the CUDA kernel here; e092_grid_check.py asks the kernel itself)."""
    import types

    import torch

    from gsclab import fcgs_entropy as E
    from gsclab import fcgs_lean as lean
    from gsclab.fcgs_bridge import fcgs

    fcgs()
    kernels = pytest.importorskip("_gridcreater")

    def kernel(xyz, values, sums, weights, offsets, resolutions, n, dims, c, levels):
        assert xyz.shape == (n, dims) and values.shape[1] == c == sums.shape[1] and values.shape[0] >= n and levels == len(resolutions) == len(offsets) - 1
        cell = ((xyz * torch.arange(1, dims + 1)).sum(1) * 1e4).long() % (len(sums) - 5)            # (the last cells stay empty)
        sums.index_add_(0, cell, (values[:n] * 1e4).int())
        weights.index_add_(0, cell, 1 + (1e4 * xyz[:, :1]).int())

    monkeypatch.setattr(kernels, "grid_creater_forward_determ", kernel)
    monkeypatch.setattr(E, "CHUNK", 16)
    monkeypatch.setattr(lean, "CHUNK", 16)
    torch.manual_seed(5)
    n, sn = 120, [0, 20, 40, 80, 120]
    mask = torch.rand(n) < 0.6
    p = {"sn": sn, "kn": [int(mask[:s].sum()) for s in sn], "tn": [int((~mask)[:s].sum()) for s in sn], "mask_fea": mask, "mask_feq": ~mask, "norm_xyz": torch.rand(n, 3),
         "freq": torch.rand(n, 27), "lat_q": torch.randn(int(mask.sum()), 256), "fe_final": torch.randn(n, 48), "geo_q": torch.randn(n, 8), "determ": True}
    off = lambda sizes: torch.tensor([0, *torch.tensor(sizes).cumsum(0).tolist()], dtype=torch.int32)                                      # noqa: E731
    ctx = types.SimpleNamespace(reso_3D=torch.tensor([5, 7], dtype=torch.int32), off_3D=off([216, 512]), reso_2D=torch.tensor([9, 11], dtype=torch.int32), off_2D=off([100, 144]))
    model = types.SimpleNamespace(feq_spatial_ctx=ctx, latdim_2_griddim_fea=torch.nn.Linear(256, 48))
    real = lean.grid
    monkeypatch.setattr(lean, "grid", lambda *a: real(*a, cells=100))                              # (more than one piece)
    with torch.no_grad():
        for s in ("fea", "feq", "geo"):
            for g in (1, 2, 3):
                want, got = (kind(model, p, s).build(g) for kind in (E.Grids, lean.LeanGrids))
                assert [t.shape for t in got] == [t.shape for t in want] and all(torch.equal(a, b) and a.abs().sum() > 0 for a, b in zip(got, want)), (s, g)


def test_fcgs_graphs_are_captured_while_nobody_pins_memory(monkeypatch):
    """The row buffer's thread pins its batches, and fcgs_passes.captured captures, under the same lock: on the card a capture is lost when another
    thread asks for new pinned memory meanwhile (6 of 6 captures; none with the lock, 2026-12-26)."""
    import contextlib
    from pathlib import Path

    import torch

    from gsclab import fcgs_error_train as ET
    from gsclab import fcgs_passes as PA

    seen = []
    monkeypatch.setattr(ET, "loaded", lambda f: {s: {"f": {"a": torch.arange(8.0)[:, None] + int(f.stem)}, "x": torch.arange(8)[:, None]} for s in ET.STREAMS})
    monkeypatch.setattr(ET.T, "pinned", lambda item: seen.append(ET.ALONE.locked()) or item)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    buffer = ET.RowBuffer([Path(f"{i}.pt") for i in range(4)], 2, 1, 0)
    buffer.start(5, 4)
    batches = [buffer.next() for _ in range(5)]
    buffer.close()
    assert len(batches) == 5 and batches[0]["fea"]["x"].shape == (4, 1) and seen == [True] * 5 and not ET.ALONE.locked()

    @contextlib.contextmanager
    def graph(of, pool):
        assert ET.ALONE.locked() and pool == "pool"
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(torch.cuda, "graph", graph)
    done = []
    assert PA.captured(lambda: done.append(ET.ALONE.locked()), "pool") == "graph" and done == [True] and not ET.ALONE.locked()


def test_fcgs_error_train_goes_on_from_a_stop_with_the_same_bits(tmp_path, monkeypatch):
    """A training that gave way to a queue, and one cut between two saves, end with the readers, the records and the dev bits of
    one that was never stopped."""
    import json

    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_error_train as ET

    def item(seed):
        out = {}
        for s in ET.STREAMS:
            d = _error_memory_rows(s, seed=seed, n=760)
            f, _ = EM.features(s, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
            out[s] = {"f": EM.pack(f), "x": d["x"].to(torch.int16), "fm0": 100.0, "part_rows": 1000, "drawn": 700, "e084_bits": {}}
        return out

    folder = tmp_path / "rows" / "seed0" / "train"
    folder.mkdir(parents=True)
    for i in range(4):
        torch.save(item(i), folder / f"{i}_0.pt")
    torch.save(item(9), tmp_path / "dev.pt")
    monkeypatch.setattr(ET, "dev_files", lambda cfg: {"dev": [tmp_path / "dev.pt"]})
    base = {"seed": 0, "arms": "E.const,V.net,E.att", "steps": 24, "batch": 32, "lr": 1e-2, "constants_lr": 10, "clip": 1.0, "train_scenes": 4,
            "buffer_scenes": 2, "refresh_every": 5, "log_every": 4, "curve_every": 8, "save_every": 10, "curve_scenes": 1, "hidden": 16,
            "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "rows_dir": str(tmp_path / "rows")}

    def run(name):
        (tmp_path / name).mkdir(exist_ok=True)
        r = ET.train({**base, "data.model_path": str(tmp_path / name)})
        records = [json.loads(line) for line in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
        state = torch.load(tmp_path / name / "checkpoint.pt", weights_only=False)["readers"]
        assert not (tmp_path / name / "resume.pt").exists()
        return r, [{k: v for k, v in rec.items() if k != "seconds"} for rec in records], state

    def equal(p, q):
        assert p[0]["dev_rows"] == q[0]["dev_rows"] and p[1] == q[1]
        for a, per in p[2].items():
            for s, state in per.items():
                assert all(torch.equal(v, q[2][a][s][k]) for k, v in state.items())

    whole = run("whole")
    assert [r["iteration"] for r in whole[1]] == [0, 4, 8, 8, 12, 16, 16, 20, 24, 24] and "earlier_attempt" not in whole[0]
    start = ET.reader_of("E.att", "geo", 0, base)
    assert not torch.equal(whole[2]["E.att"]["geo"]["bias"], start.bias)

    class Way:
        asked = 0

        def gone(self):
            Way.asked += 1
            return ["e077b"] if Way.asked == 2 else []

    monkeypatch.setattr(ET, "guest", lambda cfg: Way())
    (tmp_path / "gives").mkdir()
    with pytest.raises(SystemExit) as stop:
        run("gives")
    assert stop.value.code == ET.AGAIN == 75 and (tmp_path / "gives" / "resume.pt").exists()
    monkeypatch.setattr(ET, "guest", lambda cfg: None)
    again = run("gives")
    equal(whole, again)
    assert again[0]["earlier_attempt"] == {"resumed_after_step": 20, "records_compared": 0, "records_unequal": []}

    class Cut(ET.RowBuffer):                                            # the machine stops in step 18: the last save is step 10's
        taken = 0

        def next(self):
            Cut.taken += 1
            if Cut.taken == 18:
                self.close()
                raise KeyboardInterrupt
            return super().next()

    buffer = ET.RowBuffer
    monkeypatch.setattr(ET, "RowBuffer", Cut)
    with pytest.raises(KeyboardInterrupt):
        run("cut")
    monkeypatch.setattr(ET, "RowBuffer", buffer)
    # asked the way gsclab.fcgs_passes.Answers asks (fcgs_combined_train), a run that goes on measures once before its first step: nothing of it is logged
    asked, fit = [], ET.fit

    def noted(readers, f, x, q):
        asked.append(len(taken))
        return {name: (torch.cat(ET.in_parts(r, f, x, r.bits)), None) for name, r in readers.items()}

    class Counted(buffer):
        def next(self):
            taken.append(0)
            return super().next()

    taken = []
    monkeypatch.setattr(ET, "RowBuffer", Counted)
    monkeypatch.setattr(ET, "fit", lambda *a: fit(*a, None, noted))
    again = run("cut")
    equal(whole, again)
    assert again[0]["earlier_attempt"] == {"resumed_after_step": 10, "records_compared": 3, "records_unequal": []}
    assert sorted(set(asked)) == [0, 6, 14] and len(taken) == 14        # before step 11, at the curve's steps 16 and 24


def test_fcgs_error_readers_choice_and_verdict(tmp_path):
    """E091's analysis: the drawn rows are scaled to each part's, the simplest form within 0.05 points of the best is chosen,
    and stage 2 holds E to E084's M and to its control on the coder's bits."""
    from gsclab.analysis import fcgs_error_readers as A

    def part(gain, rows=1000, drawn=100):
        m = {"fea": 40.0, "feq": 100.0, "geo": 60.0}
        return {s: {"bits": {"FM": [0, b, b, b], "M": [0, 0.9 * b, 0.9 * b, 0.9 * b],
                             **{a: [0, 0.9 * b * (1 - g), 0.9 * b * (1 - g), 0.9 * b * (1 - g)] for a, g in gain.items()}},
                    "fm0": 0.0, "part_rows": rows, "drawn": drawn} for s, b in m.items()}

    gain = {"E.const": 0.010, "V.const": 0.0, "E.net": 0.0148, "V.net": 0.002, "E.att": 0.0152, "V.att": 0.002}
    for seed in (0, 1):
        d = tmp_path / "stage1" / f"seed{seed}"
        d.mkdir(parents=True)
        dev = {f"s{i}": [part({a: g * (1 + 0.01 * i) for a, g in gain.items()}), part(gain, rows=500)] for i in range(5)}
        (d / "results.json").write_text(json.dumps({"fcgs": {"dev_rows": dev}}))
    runs = A.dev_runs(tmp_path / "stage1")
    assert A.rows_bits(runs[0]["s0"], "M") == pytest.approx(0.9 * 3 * 200.0 * (1000 + 500) / 100)
    form, means = A.choose(runs)
    assert form == "net" and means["att"] > means["net"] > means["const"] > 0.9          # net: within 0.05 points of att
    text = "\n".join(A.stage1_lines(tmp_path / "stage1"))
    assert "**net**" in text and "E.att vs V.att" in text
    for seed in (0, 1):
        d = tmp_path / "stage2" / f"seed{seed}"
        d.mkdir(parents=True)
        scenes = {f"h{i}": {s: {k: {"FM": 1000.0, "M": 960.0, "E.net": 960.0 * (0.985 - 1e-4 * i), "V.net": 957.0 + 0.01 * i}
                                for k in ("ideal", "coded")} for s in A.STREAMS} for i in range(8)}
        (d / "results.json").write_text(json.dumps({"fcgs": {"arms": ["E.net", "V.net"], "scenes": scenes}}))
    text = "\n".join(A.stage2_lines(tmp_path / "stage2"))
    assert text.count("**成り立つ**") == 2 and "H91-T | E.net vs M" in text and "H91-E | E.net vs V.net" in text


def test_fcgs_combined_head_verdicts(tmp_path):
    """E092's block over the runs of its memories: the full head against E084's M on every row, against itself without each part, and over the
    memory without its reach, on the shared files."""
    from gsclab.analysis import fcgs_combined_head as A

    bits = {"R": {"FM": 1000.0, "R": 1000.0, "EPADKGL.att": 860.0, "FAKG.att": 980.0, "EADKGL.att": 900.0, "VPADKGL.att": 862.0, "CPADKGL.att": 859.0,
                  "EPADGL.att": 868.0, "EPADKL.att": 865.0, "EPDKGL.att": 866.0, "EPADKGL.net": 869.0, "EPADKG.att": 867.0},
            "Rp": {"FM": 1000.0, "Rp": 1000.0, "EPADKGL.att": 880.0}, "M": {"FM": 1000.0, "M": 960.0}}
    for memory, per in bits.items():
        for seed in (0, 1):
            for stage in ("stage1", "stage2"):
                (tmp_path / stage / memory / f"seed{seed}").mkdir(parents=True)
            if memory != "M":
                rows = {("M" if a == memory else a): b for a, b in per.items()}                    # the row files call any memory's own mixture M
                dev = {f"s{i}": [{s: {"bits": {a: [0.25 * b, b / 4, b / 4, b / 4 + i] for a, b in rows.items()}, "fm0": 0.0, "part_rows": 100, "drawn": 50}
                                  for s in A.STREAMS}] for i in range(5)}
                (tmp_path / "stage1" / memory / f"seed{seed}" / "results.json").write_text(json.dumps({"fcgs": {"dev_rows": dev}}))
            every = [a for a in per if a in ("FM", memory, "EPADKGL.att" if memory == "R" else "")]
            scenes = {f"h{i}": {s: {**{k: {a: 4 * per[a] + 0.01 * i * (a == "EPADKGL.att") for a in every} for k in ("ideal", "coded")}, "rows": 28,
                                    **({"on_share": {**{k: {a: b + 0.01 * i * (a == "EPADKGL.att") for a, b in per.items()} for k in ("ideal", "coded")}, "rows": 7}}
                                       if memory != "M" else {})} for s in A.STREAMS} for i in range(8)}
            (tmp_path / "stage2" / memory / f"seed{seed}" / "results.json").write_text(json.dumps({"fcgs": {"scenes": scenes}}))
    text = "\n".join(A.stage1_lines(tmp_path / "stage1"))
    assert "| R.EPADKGL.att vs FM | " in text and "| R.EPADKGL.att vs R.FAKG.att | " in text and "| R.EPADKGL.att vs Rp.EPADKGL.att | " in text and "段3" in text
    text = "\n".join(A.stage2_lines(tmp_path / "stage2"))
    got = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| H92")}
    assert set(got) == {h[0] for h in A.HYPOTHESES} and len(got) == 11
    assert all("**成り立つ**" in got[k] for k in ("H92-T", "H92-F", "H92-R", "H92-P", "H92-K", "H92-G", "H92-A", "H92-N", "H92-L"))
    assert "**小さな効き目**" in got["H92-E"] and "**成り立たない**" in got["H92-C"] and "| 全部 |" in got["H92-T"] and "| 1/4 |" in got["H92-F"]
    scenes = json.loads((tmp_path / "stage2" / "Rp" / "seed0" / "results.json").read_text())
    scenes["fcgs"]["scenes"]["h0"]["geo"]["on_share"]["rows"] = 8                                  # another share of the files
    (tmp_path / "stage2" / "Rp" / "seed0" / "results.json").write_text(json.dumps(scenes))
    with pytest.raises(AssertionError):
        A.stage2_lines(tmp_path / "stage2")
    (tmp_path / "stage2" / "M" / "seed1" / "results.json").unlink()
    assert "揃ってから" in "\n".join(A.stage2_lines(tmp_path / "stage2"))


def test_fcgs_learning_head_verdicts(tmp_path):
    """E093's block: the learning head against itself still, against a learner from an untaught head and against the learner of few steps, which is asked against the still head as
    well, and the still head against E092's, which another run has measured on the same rows; no line for E092 if the final head is E092's own."""
    from gsclab.analysis import fcgs_learning_head as A
    from gsclab.analysis import fcgs_rapid_rates as RR

    names = {"still": "EPADKGL.att+T", "learning": "EPADKGL.att+T@head=1e-3+white=1", "quick": "EPADKGL.att+T@head=1e-3+white=1+thin=131072", "fresh": "EPADKGL.att+T@head=1e-3+replay=3+fresh=1"}
    bits = {"FM": 1000.0, "R": 1000.0, names["still"]: 800.0, names["learning"]: 780.0, names["quick"]: 788.0, names["fresh"]: 830.0}

    def write(path, per, change=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        counted = {"ideal": per, "coded": {a: b for a, b in per.items() if a not in ("FM", "R")}}        # (as the queue asks for: the coder's bits of the arms alone)
        scenes = {f"h{i}": {**{s: {"rows": 28, **{k: {a: b + 0.01 * i * (a != "FM") - i * (a == change) for a, b in of.items()} for k, of in counted.items()}} for s in A.STREAMS},
                            "gaussians": 100000 * (8 - i), "parts": 1} for i in range(8)}
        path.write_text(json.dumps({"fcgs": {"scenes": scenes}}))

    for seed in (0, 1):
        assert "揃ってから" in "\n".join(A.lines(A.runs(tmp_path / "E093", tmp_path / "E092"), names))
        write(tmp_path / "E093" / "scenes" / f"seed{seed}" / "results.json", bits, names["learning"])
    text = "\n".join(A.lines(A.runs(tmp_path / "E093", tmp_path / "E092"), names))
    assert "| H93-H | probe 18の部品を抜く（E092の全部入り） | まだない |" in text                              # E092 has not measured them yet
    for seed in (0, 1):
        write(tmp_path / "E092" / "R" / f"seed{seed}" / "results.json", {"FM": 1000.0, "R": 1000.0, "EPADKGL.att": 803.0})
        write(tmp_path / "E092" / "M" / f"seed{seed}" / "results.json", {"FM": 1000.0, "M": 950.0})
    per = A.runs(tmp_path / "E093", tmp_path / "E092")
    text = "\n".join(A.lines(per, names))
    got = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| H93")}
    assert set(got) == {h[0] for h in A.HYPOTHESES} and all("**成り立つ**" in got[k] for k in ("H93-L", "H93-S", "H93-Q", "H93-N")) and "**小さな効き目**" in got["H93-H"]
    assert "| learning vs M | " in text and "| still vs FM（理想のビット） | " in text and "learning 1.0000" in text and "シーンの大きさごと（quick vs still）" in text
    assert "良いほうを選んだとき" in text and "learningのほうが悪いシーンの数：fea 0、feq 0、geo 0。" in text
    import copy
    mixed = copy.deepcopy(per)
    for run in mixed.values():
        run["h0"]["geo"]["coded"][names["learning"]] = run["h0"]["geo"]["coded"][names["still"]] + 60.0     # (the learner loses one stream of one scene)
    better, plain = A.chosen(mixed, names["still"], names["learning"]), A.paired(mixed, names["still"], names["learning"])
    assert better[1:] == pytest.approx(plain[1:]) and better[0] > 1 > plain[0] and "fea 0、feq 0、geo 1。" in "\n".join(A.lines(mixed, names))
    sizes = A.by_size(per, names["still"], names["learning"])
    assert [size for size, _ in sizes] == ["0.10〜0.20M", "0.30〜0.40M", "0.50〜0.60M", "0.70〜0.80M"]
    assert sizes[0][1]["mean"] > sizes[-1][1]["mean"] > 2                                                # (the last scenes were given the larger gain)
    few = {k: v for k, v in names.items() if k != "quick"}                                               # (an experiment without the learner of few steps)
    assert {line.split("|")[1].strip() for line in A.lines(per, few) if line.startswith("| H93")} == {"H93-L", "H93-S", "H93-H"}
    apart = tmp_path / "apart"                                                                           # (the untaught head measured on its own, on every second scene)
    for seed in (0, 1):
        write(apart / "scenes" / f"seed{seed}" / "results.json", {k: v for k, v in bits.items() if k != names["fresh"]}, names["learning"])
    assert "| H93-S | ほかのシーンで学んでいない頭から始める | まだない |" in "\n".join(A.lines(A.runs(apart, tmp_path / "E092"), names))
    for seed in (0, 1):
        path = apart / "fresh" / f"seed{seed}" / "results.json"
        write(path, {k: bits[k] for k in ("FM", "R", names["fresh"])})
        d = json.loads(path.read_text())
        d["fcgs"]["scenes"] = {k: v for k, v in d["fcgs"]["scenes"].items() if int(k[1:]) % 2 == 0}
        path.write_text(json.dumps(d))
    part = A.runs(apart, tmp_path / "E092")
    lines = {line.split("|")[1].strip(): line for line in A.lines(part, names) if line.startswith("| H93")}
    assert "(4/4)" in lines["H93-S"] and "(8/8)" in lines["H93-L"] and "**成り立つ**" in lines["H93-S"]
    assert A.paired(part, names["fresh"], names["learning"]) == pytest.approx(A.paired(per, names["fresh"], names["learning"])[::2])
    assert [size for size, _ in A.by_size(part, names["fresh"], names["learning"])] == ["0.20〜0.20M", "0.40〜0.40M", "0.60〜0.60M", "0.80〜0.80M"]
    # the same arms' real files on every scene: H93-S is read on them, as long as they agree with the counted bits where both are there
    def filed(learning: float) -> str:
        for seed in (0, 1):
            for arm, each in (("still", lambda i: 800 + 0.01 * i), ("fresh", lambda i: 830 + 0.01 * i), ("learning", lambda i: learning - 0.99 * i)):
                path = apart / "rapid" / "lmb0.0004" / f"{arm}_seed{seed}" / "encode" / "results.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"fcgs": {"scenes": {f"h{i}": _made_up_file(100000 * (8 - i), 0.01, {s: each(i) for s in A.STREAMS}) for i in range(8)}}}))
        return "\n".join(A.lines(A.runs(apart, tmp_path / "E092"), names, apart))
    text = filed(780.0)
    lines = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| H93")}
    assert "(8/8)" in lines["H93-S"] and "。実ファイル）" in lines["H93-S"] and "**成り立つ**" in lines["H93-S"] and "実ファイル" not in lines["H93-L"]
    assert "freshの2つの測り方がそろう8シーンで" in text and "| learning vs fresh（実ファイル） | " in text and "| fresh vs still（実ファイル） | " in text
    assert "(4/4)" in next(line for line in text.splitlines() if line.startswith("| fresh vs M | "))      # (M has no files: with it the counted bits, where they are)
    run = A.runs(apart, tmp_path / "E092")[0]
    assert abs(A.total(run["h3"], A.FILED["learning"]) / 8 - RR.size(_made_up_file(500000, 0.01, {s: 780 - 0.99 * 3 for s in A.STREAMS}), RR.MAIN)) < 1e-6
    lines = {line.split("|")[1].strip(): line for line in filed(790.0).splitlines() if line.startswith("| H93")}
    assert "(4/4)" in lines["H93-S"] and "実ファイル" not in lines["H93-S"]                              # (more than 0.1 points apart: the counted bits stay)
    own = {**names, "still": "EPADKGL.att"}
    for run in per.values():
        for rec in run.values():
            for s in A.STREAMS:
                for kind in ("ideal", "coded"):
                    rec[s][kind]["EPADKGL.att"] = rec[s][kind][names["still"]]
    assert "H93-L" in "\n".join(A.lines(per, own)) and "H93-H" not in "\n".join(A.lines(per, own))      # (the final head is E092's own)
    scenes = json.loads((tmp_path / "E092" / "R" / "seed0" / "results.json").read_text())
    scenes["fcgs"]["scenes"]["h0"]["geo"]["rows"] = 27
    (tmp_path / "E092" / "R" / "seed0" / "results.json").write_text(json.dumps(scenes))
    with pytest.raises(AssertionError):
        A.runs(tmp_path / "E093", tmp_path / "E092")


def test_fcgs_learning_head_forms(tmp_path):
    """The learner's saving apart by the form of the calculation: a run joined out of two forms says which scene is whose; one form alone gives no line."""
    from gsclab.analysis import fcgs_learning_head as A

    key = {"still": "s", "learning": "s@l", "fresh": "s@f"}

    def write(folder, seed, per, joined=None):
        path = tmp_path / folder / f"seed{seed}" / "results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        counted = {"ideal": {"FM": 1000.0, **per}, "coded": per}
        d = {"scenes": {f"h{i}": {**{s: {"rows": 8, **{k: dict(v) for k, v in counted.items()}} for s in A.STREAMS}, "gaussians": 100000 * (i + 1), "parts": 1} for i in range(6)}}
        if joined:
            d["joined"] = [{"module": m, "scenes": [f"h{i}" for i in ids]} for m, ids in joined]
        path.write_text(json.dumps({"fcgs": d}))

    for seed in (0, 1):
        write("scenes", seed, {"s": 800.0, "s@l": 792.0})
        write("fresh", seed, {"s@f": 825.0})
    assert A.forms(tmp_path / "scenes" / "seed0" / "results.json") == {f"h{i}": "前" for i in range(6)} and A.forms(tmp_path / "nowhere.json") == {}
    assert A.form_lines(A.runs(tmp_path, tmp_path), key, tmp_path) == []
    write("scenes", 0, {"s": 800.0, "s@l": 792.0}, [("gsclab.fcgs_final", (0, 1, 2, 3)), ("gsclab.fcgs_fused", (4, 5))])
    write("fresh", 0, {"s@f": 825.0}, [("gsclab.fcgs_final", (0, 1)), ("gsclab.fcgs_fused", (2, 3, 4, 5))])
    for folder, per in (("scenes", {"s": 800.0, "s@l": 784.0}), ("fresh", {"s@f": 825.0})):
        write(folder, 1, per, [("gsclab.fcgs_fused", range(6))])
    still, fresh = A.form_lines(A.runs(tmp_path, tmp_path), key, tmp_path)
    assert "前／前 +1.000 ± 0.000 (4/4)、新／新 +1.750 ± " in still and "(8/8)。" in still
    assert "前／前 +4.000 ± 0.000 (2/2)、前／新 +4.000 ± 0.000 (2/2)、新／新 " in fresh and "(8/8)。" in fresh
    assert still in "\n".join(A.lines(A.runs(tmp_path, tmp_path), key, tmp_path))


def test_fcgs_learning_head_e094_arms(tmp_path, monkeypatch):
    """E094's head and arms follow from the readings of H93-L and H93-H alone, as its addendum's table says; the file is written once, and only from both seeds."""
    import yaml

    from gsclab.analysis import fcgs_learning_head as A

    monkeypatch.setattr(A, "chosen_form", lambda root=None: A.FORMS[0])
    v, e = A.FORMS[0], A.E092_FULL
    ways = yaml.safe_load(A.CONFIG.read_text())["runs"]["learning"].split("@")[1]
    assert A.e094_ways("成り立つ", "成り立つ") == {"head": v, "judged": "learning", "arms": {"still": v, "learning": f"{v}@{ways}"}} == A.e094_ways("成り立つ", "小さな効き目")
    assert A.e094_ways("小さな効き目", "成り立つ") == {"head": v, "judged": "still", "arms": {"still": v}} == A.e094_ways("成り立たない", "小さな効き目")
    assert A.e094_ways("成り立つ", "成り立たない") == {"head": e, "judged": "learning", "arms": {"still": e, "learning": f"{e}@{ways}"}}
    assert A.e094_ways("成り立たない", "成り立たない") == {"head": e, "judged": "still", "arms": {"still": e}}

    def run(still, learning, full):
        return {f"h{i}": {s: {"rows": 8, "ideal": {}, "coded": {v: still + i, f"{v}@{ways}": learning + i, "E092": full + i}} for s in A.STREAMS} | {"gaussians": 100} for i in range(5)}

    path = tmp_path / "e094.yaml"
    monkeypatch.setattr(A, "runs", lambda: {0: run(1000.0, 990.0, 1020.0)})
    with pytest.raises(AssertionError):
        A.write_e094(path)                                               # (one seed only)
    assert not path.exists()
    monkeypatch.setattr(A, "runs", lambda: {s: run(1000.0, 990.0, 1020.0) for s in (0, 1)})
    text = A.write_e094(path)
    assert "H93-L (goes on learning against still): 成り立つ; H93-H" in text and yaml.safe_load(path.read_text()) == A.e094_ways("成り立つ", "成り立つ")
    with pytest.raises(AssertionError):
        A.write_e094(path)                                               # (never twice)
    (path).unlink()
    monkeypatch.setattr(A, "runs", lambda: {s: run(1000.0, 997.0, 990.0) for s in (0, 1)})          # (0.3 %: a small effect; and the older head is better)
    A.write_e094(path)
    assert yaml.safe_load(path.read_text()) == {"head": e, "judged": "still", "arms": {"still": e}}


def test_fcgs_learning_head_kilobytes():
    """The differences in kB against the rows: a straight line comes back as it was put in, with the seeds averaged and only the scenes that both arms were measured on."""
    from gsclab.analysis import fcgs_learning_head as A

    def run(off):
        scenes = {}
        for i in range(8):
            rows = 100000 * (i + 1)
            kb = {"fea": 10.0 + 5.0 * rows / 1e6, "feq": 80.0, "geo": 40.0 * math.log2(rows / 5e4)}
            scenes[f"h{i}"] = {s: {"rows": rows, "ideal": {}, "coded": {"b": 8e6, "a": 8e6 - 8e3 * (kb[s] + off)}} for s in A.STREAMS}
        scenes["h7"]["geo"]["coded"].pop("a")                            # (not measured)
        return scenes

    per = {0: run(-1.0), 1: run(1.0)}
    got = A.kilobytes(per, "b", "a", "fea")
    assert len(got) == 7 and got[0] == pytest.approx((0.1, 10.5)) and got[-1] == pytest.approx((0.7, 13.5))
    assert A.straight([x for x, _ in got], [y for _, y in got]) == pytest.approx((10.0, 5.0, 1.0))
    text = A.kilobyte_lines(per, {"learning": "a", "fresh": "b"}, "learning", "fresh")
    line = {x.split("|")[1].strip(): x for x in text if x.startswith("|")}
    assert "| +10.0 +5.0 | 1.00 |" in line["fea"] and line["geo"].endswith("| 1.00 |") and "0.10 → +10.5、0.25 → +11.2" in line["fea"].replace("+11.3", "+11.2")
    assert "| +80.000 ± 0.000 (7/7) |" in line["feq"] and "| +80.0 +0.0 | nan | nan |" in line["feq"]


def test_fcgs_learning_head_form(tmp_path):
    """The final head's form by the note's rule: the symbols' form unless it takes off more than 0.05 points of FM's bits less than the form with FM's errors, on dev's drawn rows scaled to
    all rows; and the arms' names with that form in them."""
    from gsclab.analysis import fcgs_learning_head as A

    symbols, errors = A.FORMS
    assert (symbols, errors) == ("VPADKGL.att+AT", "EPADKGL.att+AT")

    def write(lead, seed=0):
        """The symbols' form ahead by `lead` points of FM's bits in every scene; the two parts differ in their rows, and in how much the forms take off."""
        path = tmp_path / "head" / f"seed{seed}" / "results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        part = lambda rows, less, own: {s: {"bits": {"FM": [90.0, 100.0, 200.0, 200.0], errors: [90.0, 100.0 - 6.0 * less, 200.0, 200.0],
                                                     symbols: [90.0, 100.0 - 6.0 * less - 6.0 * own, 200.0, 200.0]}, "fm0": 10.0, "part_rows": rows, "drawn": 100} for s in A.STREAMS}
        # 1,000,000 and 250,000 rows of 6 bits: the second part counts a quarter of the first, so that lead = (4 a + b) / 5
        scenes = {f"d{i}": [part(1000000, 20.0 + i, 1.25 * lead - 0.25), part(250000, 5.0, 1.0)] for i in range(4)}
        path.write_text(json.dumps({"fcgs": {"dev_rows": scenes}}))
        return path

    path = write(0.3)
    got, other = A.dev_savings(path, symbols), A.dev_savings(path, errors)
    assert other == pytest.approx([(4 * (20.0 + i) + 5.0) / 5 for i in range(4)]) and [a - b for a, b in zip(got, other)] == pytest.approx([0.3] * 4)
    config = tmp_path / "e093.yaml"
    config.write_text('runs: {still: "{head}", learning: "{head}@head=1e-3+white=1", fresh: "{head}@head=1e-3+fresh=1"}\n')
    for lead, form in ((0.3, symbols), (0.0, symbols), (-0.04, symbols), (-0.06, errors), (-1.0, errors)):
        write(lead)
        write(-lead, seed=1)                                                                             # (seed 1 has no say)
        assert A.chosen_form(tmp_path) == form
        assert A.arms(config, tmp_path) == {"still": form, "learning": form + "@head=1e-3+white=1", "fresh": form + "@head=1e-3+fresh=1"}
    text = "\n".join(A.head_lines(tmp_path))
    assert f"選んだ形：**{errors}**" in text and "| 0 | 差（VPADKGL.att+AT − EPADKGL.att+AT） | −1.000 ± 0.000 (0/4) |" in text and "| 1 | 差" in text
    assert A.head_lines(tmp_path / "nothing") == []
    config.write_text("runs: {}\n")
    assert A.arms(config, tmp_path / "nothing") == {}                                                    # (not filled in yet)


def test_quiet_wait_asks_and_sleeps_before_the_real_call(tmp_path):
    """The library a job is started with (gsclab.launch.quiet_wait): it asks the stream (or event) until the card is done and only then makes the real call, also before a copy to memory that is not
    pinned, not before one to pinned memory; an error is handed on. Against a made-up libcudart that counts its calls."""
    import shutil
    import subprocess

    from gsclab import launch

    if not shutil.which("gcc"):
        pytest.skip("no compiler")
    (tmp_path / "cudart.c").write_text("""
#include <stddef.h>
int asked, left, synced, copied, cleared;
int cudaStreamQuery(void *s) { ++asked; return left < 0 ? 7 : left-- > 0 ? 600 : 0; }
int cudaEventQuery(void *e) { return cudaStreamQuery(e); }
int cudaStreamSynchronize(void *s) { ++synced; return left < 0 && left != -1 ? 7 : 0; }
int cudaEventSynchronize(void *e) { ++synced; return 0; }
int cudaHostGetFlags(unsigned *f, void *p) { return p == (void *) 16 ? 0 : 1; }
int cudaGetLastError(void) { ++cleared; return 1; }
int cudaMemcpyAsync(void *d, const void *s, size_t n, int kind, void *st) { ++copied; return 0; }
""")
    (tmp_path / "main.c").write_text("""
#include <stddef.h>
#include <stdio.h>
extern int asked, left, synced, copied, cleared;
int cudaStreamSynchronize(void *); int cudaEventSynchronize(void *); int cudaMemcpyAsync(void *, const void *, size_t, int, void *);
#define SHOW(what, call) do { asked = synced = copied = cleared = 0; int rc = call; printf(what " %d %d %d %d %d\\n", rc, asked, synced, copied, cleared); } while (0)
int main(void) {
    left = 9; SHOW("stream", cudaStreamSynchronize(0));
    left = 3; SHOW("event", cudaEventSynchronize(0));
    left = 5; SHOW("to pageable", cudaMemcpyAsync((void *) 8, 0, 4, 2, 0));
    left = 5; SHOW("to pinned", cudaMemcpyAsync((void *) 16, 0, 4, 2, 0));
    left = 5; SHOW("to the card", cudaMemcpyAsync((void *) 8, 0, 4, 1, 0));
    left = -5; SHOW("error", cudaStreamSynchronize(0));
    return 0;
}
""")
    run = lambda *a, **k: subprocess.run([str(x) for x in a], check=True, capture_output=True, text=True, **k).stdout
    run("gcc", "-shared", "-fPIC", "-o", tmp_path / "libcudart.so.12", tmp_path / "cudart.c", "-Wl,-soname,libcudart.so.12")
    run("gcc", "-o", tmp_path / "main", tmp_path / "main.c", tmp_path / "libcudart.so.12")
    built = launch.quiet_wait("train", tmp_path / "cache")
    assert built and Path(built).exists() and launch.quiet_wait("train", tmp_path / "cache") == built and len(list((tmp_path / "cache").iterdir())) == 1
    assert launch.quiet_wait("decode-time", tmp_path / "cache") is None                                  # (a job that measures time waits as the driver does)
    env = {"LD_LIBRARY_PATH": str(tmp_path)}
    # rc, asked, synced, copied, cleared
    assert run(tmp_path / "main", env=env).splitlines() == ["stream 0 0 1 0 0", "event 0 0 1 0 0", "to pageable 0 0 0 1 0", "to pinned 0 0 0 1 0", "to the card 0 0 0 1 0", "error 7 0 1 0 0"]
    assert run(tmp_path / "main", env={**env, "LD_PRELOAD": built}).splitlines() == ["stream 0 10 1 0 0", "event 0 4 1 0 0", "to pageable 0 6 0 1 1", "to pinned 0 0 0 1 0", "to the card 0 0 0 1 0",
                                                                                     "error 7 1 1 0 0"]


def test_quiet_wait_is_left_out_when_asked(tmp_path, monkeypatch):
    from gsclab import launch

    monkeypatch.setenv("GSCLAB_QUIET_WAIT", "0")
    assert launch.quiet_wait("train", tmp_path) is None and not list(tmp_path.iterdir())
    monkeypatch.delenv("GSCLAB_QUIET_WAIT")
    monkeypatch.setenv("PATH", str(tmp_path))                                                            # (no compiler: the job starts without it)
    assert launch.quiet_wait("train", tmp_path / "cache") is None


# ---------------------------------------------------------------- the reader that also infers the copy's source (E091 + E086's idea)

def _combined_rows(stream, seed=4):
    import torch

    from gsclab import fcgs_error_memory as EM

    d = _error_memory_rows(stream, seed=seed)
    f, _ = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    return EM.unpack(EM.pack(f), "cpu"), d["x"], d["g"]


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_combined_reader_without_the_update_is_e091_s(stream):
    """One pass is E091's reader, with the same start; two passes whose update is switched off give the same mixtures;
    the scene memory's extra gap and stage start without weight."""
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_combined_reader import CombinedReader

    f, x, g = _combined_rows(stream)
    scene = {**f, "gap": torch.where(f["gap"] == 2, 3, f["gap"]), "stats": torch.cat([f["stats"], torch.ones_like(f["stats"][..., :1])], -1)}
    for form in EM.FORMS:
        for own in (True, False):
            old, one = EM.Reader(stream, form, own, seed=5), CombinedReader(stream, form, own, False, seed=5)
            both, wide = CombinedReader(stream, form, own, True, seed=5), CombinedReader(stream, form, own, True, gaps=4, seed=5)
            auto, all_ = (CombinedReader(stream, form, own, post, seed=5, past=True) for post in (False, True))
            assert old.state_dict().keys() == one.state_dict().keys()
            assert all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), one.state_dict().values()))
            with torch.no_grad():
                for name, q in old.named_parameters():
                    q.add_(0.05 * torch.randn(q.shape, generator=g))
                    dict(one.named_parameters())[name].copy_(q)
                    for r in (both, wide, auto, all_):
                        to = dict(r.named_parameters())[name]
                        to[tuple(slice(0, k) for k in q.shape)] = q                 # the first inputs; the added ones keep weight 0
                for r in (both, wide, all_):
                    r.temper.zero_()
                ref = old(f)
                assert all(torch.allclose(a, b, rtol=1e-6, atol=1e-5) for a, b in zip(ref, one(f)))
                for r, given in ((both, f), (wide, scene), (auto, f), (all_, f)):
                    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-4) for a, b in zip(ref, r(given, x)))
                both.temper.fill_(0.5)
                got = both.bits(f, x)
                here = both.by_block.here[0]
                assert torch.allclose(got[:, here], old.bits(f, x)[:, here], atol=1e-3)               # nothing is decoded before block 0
                assert not torch.allclose(got, old.bits(f, x), atol=1e-2)


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_combined_reader_reads_only_decoded_symbols(stream):
    """A block's mixture does not change with the symbols of its own and later blocks, nor with the later channel groups' features;
    going block by block as the codec does gives the whole row's mixtures; every parameter gets a gradient."""
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_combined_reader import BLOCK, CombinedReader

    f, x, g = _combined_rows(stream, seed=8)
    n = len(x)
    f.update(like=36 * torch.rand(n, 64, 4, generator=g) ** 3, hue=torch.randn(n, 48, generator=g).clamp(-3, 3))
    f.update(lay=torch.randn(n, 24, generator=g), apart=torch.cat([torch.randn(n, 64, 6, generator=g), torch.rand(n, 64, 4, generator=g)], -1))
    for form in EM.FORMS:
        for own, post, past, copies, block, alone, colour, pick, around, local in (
                (True, True, False, True, None, False, False, False, False, False), (False, True, False, True, 3, False, False, False, False, False),
                (True, False, False, True, None, False, False, False, False, False), (True, False, True, True, 1, False, False, False, True, False),
                (True, True, True, True, None, False, False, True, False, False), (True, True, True, False, None, False, False, False, False, False),
                (True, True, True, True, 1, True, False, True, False, False), (True, True, True, True, 1, True, True, False, True, False),
                (True, False, True, True, None, False, True, False, False, False), (False, True, False, True, None, True, False, False, True, False),
                (True, True, True, True, 1, True, stream == "geo", False, True, True), (False, True, False, True, 3, False, False, False, False, True),
                (True, False, True, False, 1, True, False, False, True, True)):
            if colour and stream != "geo":
                continue
            r = CombinedReader(stream, form, own, post, seed=2, past=past, copies=copies, block=block, alone=alone, colour=colour, pick=pick, around=around, local=local)
            with torch.no_grad():
                for p in r.parameters():
                    p.add_(0.05 * torch.randn(p.shape, generator=g))
                order = r.by_block
                sizes = [len(range(*h.indices(r.C))) for h in order.here]
                assert sum(sizes) == r.C and (block or BLOCK[stream]) in (None, max(sizes))
                assert sorted(c for h in order.here for c in range(*h.indices(r.C))) == list(range(r.C))
                whole = r(f, x)
                assert torch.allclose(whole[2].sum(-1), torch.ones(()), atol=1e-5) and (whole[1] > 0).all()
                assert (whole[2][..., -16 - r.U:].sum(-1).max() < 1e-6) == (not copies) and whole[0].shape[-1] == f["m"].shape[-1] + 16 + r.U + 2 * local
                ev, now = r.begin(n, "cpu"), -1
                for b, here in enumerate(order.here):
                    j = int(order.group[b])
                    fj = {k: v.clone() for k, v in f.items()}
                    later = [c for c, k in enumerate(r.col.group.tolist()) if k > j]
                    for key in ("m", "ls", "lw", "A", "h"):
                        fj[key][:, later] = 0.7
                    for key in ("y", "stats", "lw_all", "logw"):
                        fj[key][:, j + 1:] = -0.3
                    if j != now:
                        group, now = r.group(fj, j), j
                    got = r.block(group, ev, b)
                    if pick:                                            # (rounding may swap the 16th and the 17th candidate: the mixtures, not their lists)
                        d = torch.stack([EM.mixture_bits(x[:, here] + k, *got) - EM.mixture_bits(x[:, here] + k, *(w[:, here] for w in whole)) for k in (-2, 0, 1)])
                        assert d.abs().max() < 0.3 and d.abs().mean() < 2e-3, (form, own, post, past, b, d.abs().max(), d.abs().mean())
                    else:
                        assert all(torch.allclose(a, w[:, here], rtol=1e-3, atol=1e-3) for a, w in zip(got, whole)), (form, own, post, past, b)
                    r.decoded(group, ev, b, x[:, here])
                    cut = x.clone()
                    for h in order.here[b:]:
                        cut[:, h] = 3.0
                    if b in (0, 1, len(order.here) - 1):
                        assert all(torch.allclose(a[:, here], w[:, here], rtol=1e-4, atol=1e-4) for a, w in zip(r(f, cut), whole))
            r.bits(f, x).sum().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in r.parameters())


def test_fcgs_local_factor_and_its_gradient():
    """The elimination's factor and inverse are LAPACK's; their gradient is that of the numbers (both in double precision)."""
    import torch

    from gsclab.fcgs_local import Factor, steps_of

    g = torch.Generator().manual_seed(1)
    for D in (1, 2, 7, 19):
        a = torch.randn(5, D, D + 3, generator=g, dtype=torch.float64)
        P = a @ a.transpose(-1, -2) + 0.1 * torch.eye(D, dtype=torch.float64)
        L, inverse = steps_of(P)
        want = torch.linalg.cholesky(P)
        assert torch.allclose(L, want, atol=1e-10) and torch.allclose(inverse @ want, torch.eye(D, dtype=torch.float64).expand(5, D, D), atol=1e-9)
        assert (torch.triu(L, 1) == 0).all() and (torch.triu(inverse, 1) == 0).all()
    a = torch.randn(3, 4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    u, v = torch.randn(3, 4, 4, generator=g, dtype=torch.float64), torch.randn(3, 4, 4, generator=g, dtype=torch.float64)

    def work(a):
        L, inverse = Factor.apply(a @ a.transpose(-1, -2) + 0.1 * torch.eye(4, dtype=torch.float64))
        return (L * u).sum() + (torch.tril(inverse) * v).sum() + torch.log(L.diagonal(dim1=-2, dim2=-1)).sum()

    assert torch.autograd.gradcheck(work, (a,))


@pytest.mark.parametrize("stream,size,around", [("geo", 1, True), ("geo", 3, False), ("feq", 1, True), ("feq", None, False)])
def test_fcgs_local_regression_against_plain_algebra(stream, size, around):
    """What `Relations` says of a channel is the place and the scale of the neighbourhood's Student-t given the columns in front and the channels of the blocks before, computed
    from the full matrices row by row; a row without candidates gets the prior's; in the coding order of feq the three colours come one after the other."""
    import numpy as np
    import torch

    from gsclab.fcgs_combined_reader import CombinedReader, covered

    f, x, g = _combined_rows(stream, seed=4)
    f, x = {k: v[300:306].clone() for k, v in f.items()}, x[300:306]
    f.update(apart=torch.cat([torch.randn(6, 64, 6, generator=g), torch.rand(6, 64, 4, generator=g)], -1), lay=torch.randn(6, 24, generator=g))
    f = covered({**f, "bare": torch.tensor([0.0, 0, 0, 0, 0, 1])}, torch.tensor([False] * 5 + [True]))
    r = CombinedReader(stream, "const", True, False, seed=2, past=True, block=size, around=around, local=True).double()
    f, x = {k: v.double() if v.is_floating_point() else v for k, v in f.items()}, x.double()
    rel, C = r.relations, r.C
    r.turns = {k: v.double() for k, v in r.turns.items()}
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g, dtype=torch.float64))
        read, s = r.read(f)
        z = ((x - s["mu"]) * torch.exp(-s["lp"])).clamp(-5, 5)
        at, ls = rel.predict(read["_local"], z, r.turns)
        logw = rel.weights(f)
    turn = [c for h in r.by_block.here for c in range(*h.indices(C))]
    assert turn == torch.sort(torch.arange(C) % 3, stable=True).indices.tolist() if stream == "feq" else turn == list(range(C))
    e = (s["e"] * torch.exp(-s["lk"])).clamp(-5, 5).numpy()
    unit = (0.5 * f["logd"][:, 15]).exp()[:, None, None]
    front = torch.cat([(f["offsets"] / unit).clamp(-6, 6), *([-f["apart"][..., :6]] if around else [])], -1).numpy()
    F, H = front.shape[-1], rel.H
    assert rel.front == F == (9 if around else 3)
    for i in range(6):
        data = np.concatenate([front[i], e[i][:, turn]], 1)
        y = np.concatenate([np.zeros(F), z[i].numpy()[turn]])
        for h in range(H):
            w = np.exp(logw[i, h].numpy()) * (i < 5)
            kappa, nu = float(rel.log_kappa[h].exp()), float(rel.log_nu[h].exp())
            m0, tri = rel.at0[h].detach().numpy(), np.tril(rel.tri[h].detach().numpy())
            mean = (w @ data + kappa * m0) / (w.sum() + kappa)
            P = nu * tri @ tri.T + 1e-3 * (nu + w.sum()) * np.eye(F + C) + (data - mean).T @ ((data - mean) * w[:, None]) + kappa * np.outer(m0 - mean, m0 - mean)
            for b, here in enumerate(r.by_block.here):
                cols = list(range(*here.indices(C)))
                k = F + int(r.by_block.before[b].sum())
                for c in cols:
                    j = F + turn.index(c)
                    A = np.linalg.solve(P[:k, :k], np.stack([P[:k, j], y[:k] - mean[:k]], 1))
                    place = mean[j] + P[j, :k] @ A[:, 1]
                    var = (P[j, j] - P[j, :k] @ A[:, 0]) * (1 + (y[:k] - mean[:k]) @ A[:, 1]) / (nu + w.sum() + k) * (1 + 1 / (w.sum() + kappa))
                    assert abs(float(at[i, c, h]) - place) < 1e-6 * (1 + abs(place)), (i, h, c)
                    assert abs(float(ls[i, c, h]) - 0.5 * np.log(var) - float(rel.log_width[h, turn.index(c)])) < 1e-6, (i, h, c)


@pytest.mark.parametrize("stream,own,past", [("geo", True, False), ("geo", False, False), ("feq", True, False), ("geo", True, True), ("feq", False, True)])
def test_fcgs_combined_reader_against_plain_loops(stream, own, past):
    """The two passes of the const form, written out row by row, channel by channel and candidate by candidate from the module's
    text in double precision."""
    import math

    import torch

    from gsclab.fcgs_combined_reader import CombinedReader

    f, x, g = _combined_rows(stream, seed=6)
    f, x = {k: v[300:304] for k, v in f.items()}, x[300:304]
    r = CombinedReader(stream, "const", own, True, seed=2, past=past)
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.2 * torch.randn(p.shape, generator=g))
        got = r(f, x)
    F = {k: v.double().numpy() for k, v in f.items() if v.is_floating_point()}
    top, X = f["top"].tolist(), x.double().numpy()
    P = {k: v.detach().double().numpy() for k, v in r.named_parameters()}
    group, blocks = r.col.group.tolist(), [list(range(*h.indices(r.C))) for h in r.by_block.here]
    names = {k: i for i, k in enumerate(r.names)}
    O, C = r.O, r.C

    def clamp(v, a, b):
        return min(max(v, a), b)

    def mass(v, m, s):
        t, s = abs(v - m), s * math.sqrt(2)
        return 0.5 * (math.erfc((t - 0.5) / s) - math.erfc((t + 0.5) / s))

    def softmax(v):
        big = max(v)
        e = [math.exp(a - big) for a in v]
        return [a / sum(e) for a in e]

    for i in range(len(X)):
        pi = [[math.exp(a) for a in F["lw"][i, c]] for c in range(C)]
        mu = [sum(p * m for p, m in zip(pi[c], F["m"][i, c])) for c in range(C)]
        lp = [sum(p * 0.5 * math.log(math.exp(2 * s) + 1 / 12) for p, s in zip(pi[c], F["ls"][i, c])) for c in range(C)]
        v = F["v"][i]
        e = [[F["e"][i, k, c] if own else clamp(v[k, c] - mu[c], -64, 64) for c in range(C)] for k in range(64)]
        lk = [[F["lk"][i, k, c] if own else lp[c] for c in range(C)] for k in range(64)]
        z = [[(e[k][c] * math.exp(-lk[k][c])) if own else (v[k, c] - mu[c]) * math.exp(-lp[c]) for c in range(C)] for k in range(64)]
        y = [[(v[k, c] - mu[c]) * math.exp(-lp[c]) for c in range(C)] for k in range(64)]

        def one_channel(c, ranges, u16, mine, errors=()):
            """(means, scales, probabilities, and the first pass's (FM', A', centres, h')) of channel c; ranges [3][64] weights;
            errors: (channel, FM's error in its widths) of what is decoded, for `past`."""
            seen = [d for d in range(C) if group[d] <= group[c]]
            z_seen = range(C) if own else seen
            rows = [math.log((sum(min(z[k][d] ** 2, 36) for k in range(16) for d in z_seen) / 16 / len(z_seen) + 0.05) / 1.05),
                    math.log((sum(min(y[k][d] ** 2, 36) for k in range(16) for d in seen) / 16 / len(seen) + 0.05) / 1.05)]
            D, Y = ([sum(u[k] * clamp(t[k][c], -3, 3) for k in range(64)) for u in ranges] for t in (z, y))
            l, m2 = ([math.log((sum(u[k] * min(t[k][c] ** 2, 36) for k in range(64)) + 0.05) / 1.05) for u in ranges] for t in (z, y))
            read = l + m2 + rows
            q = {k: P["bias"][c, n] for k, n in names.items()}
            for n, k in enumerate(("b", "c", "a")):
                q[k] += sum(a * b for a, b in zip(P["lin"][c, n], read)) + sum(a * b for a, b in zip(P["lin_own"][c, n], mine))
            shift = P["bias"][c, len(names): O - 1]
            move = math.exp(lp[c]) * sum(a * b for a, b in zip(shift, D + Y))
            for d, err in errors if past else ():
                told = clamp(err, -3, 3), math.log((min(err ** 2, 36) + 0.05) / 1.05)
                said = [P["lin_past"][c, n, d] * told[0] + P["lin_past"][c, n, C + d] * told[1] for n in range(3)]
                move += math.exp(lp[c]) * said[0]
                q["b"] += said[1]
                q["a"] += said[2]
            fm = [(m + move, math.exp(s + clamp(q["b"], -4, 4)), p) for m, s, p in zip(F["m"][i, c], F["ls"][i, c], pi[c])]
            share = 1 / (1 + math.exp(-(F["A"][i, c] + q["a"])))
            hh = F["h"][i, c] * math.exp(clamp(q["c"], -4, 4))
            centre = []
            for k in range(64):
                pull = q["kap"] * clamp(v[k, c] - e[k][c] - mu[c], -64, 64)
                centre.append(v[k, c] + pull + ((1 + q["rho"]) * math.exp(clamp(q["tau"] * (lp[c] - lk[k][c]), -4, 4)) - 1) * e[k][c])
            mine16 = [centre[k] for k in top[i][group[c]]]
            avg = sum(u * a for u, a in zip(u16, mine16))
            var = sum(u * (a - avg) ** 2 for u, a in zip(u16, mine16))
            broad = math.sqrt((hh * math.exp(clamp(q["d"], -6, 4))) ** 2 + 1e-4 + math.exp(clamp(q["ks"], -6, 4)) * var)
            inside = softmax([0.0, P["bias"][c, O - 1]])
            means = [m for m, _, _ in fm] + mine16 + [avg]
            scales = [s for _, s, _ in fm] + [hh] * 16 + [broad]
            probs = [(1 - share) * p for _, _, p in fm] + [share * inside[0] * u for u in u16] + [share * inside[1]]
            return means, scales, probs, (fm, share, centre, hh)

        flat = [[1 / 16] * 16 + [0.0] * 48, [1 / 64] * 64]
        L, gain, z2 = {}, {}, {}
        for b, cols in enumerate(blocks):
            done = [c for a in blocks[:b] for c in a]
            j = group[cols[0]]
            prior = [math.exp(a) for a in F["logw"][i, j]]
            S = [[sum(P["temper"][n, b, c] * L[c][k] for c in done) for k in range(64)] for n in range(3)]
            u16 = softmax([math.log(p) + S[0][k] for p, k in zip(prior, top[i][j])])
            ranges = [[0.0] * 64, softmax(S[1][:16]) + [0.0] * 48, softmax(S[2])]
            for u, k in zip(u16, top[i][j]):
                ranges[0][k] = u
            mine = [clamp(sum(gain[c] for c in done), -12, 12) / 4, -sum(u * math.log(u) for u in u16), max(u16),
                    math.log((sum(z2[c] for c in done) + 0.05) / (len(done) + 0.05))]
            errors = [(c, (X[i, c] - mu[c]) * math.exp(-lp[c])) for c in done]
            for c in cols:
                means, scales, probs, _ = one_channel(c, ranges, u16, mine, errors)
                for t, want in enumerate((means, scales, probs)):
                    assert torch.allclose(got[t][i, c].double(), torch.tensor(want, dtype=torch.float64), rtol=2e-3, atol=2e-3), (i, b, c, t)
            for c in cols:                                                          # the first pass gives the evidence
                before = [[0.0] * 64, *flat]
                for u, k in zip(prior, top[i][j]):
                    before[0][k] = u
                means, scales, probs, (fm, share, centre, hh) = one_channel(c, before, prior, [0.0] * 4)
                p_fm = sum(p * mass(X[i, c], m, s) for m, s, p in fm)
                L[c] = [math.log(max((1 - share) * p_fm + share * mass(X[i, c], a, hh), 1e-9)) for a in centre]
                raw = sum(p * mass(X[i, c], m, math.exp(s)) for m, s, p in zip(F["m"][i, c], F["ls"][i, c], pi[c]))
                one = sum(p * mass(X[i, c], m, s) for m, s, p in zip(means, scales, probs))
                gain[c] = clamp(math.log(max(one, 1e-9)) - math.log(max(raw, 1e-9)), -6, 6)
                z2[c] = min(((X[i, c] - mu[c]) * math.exp(-lp[c])) ** 2, 36)


def test_fcgs_combined_reader_finds_the_copied_candidate():
    """A row whose symbols are candidate 5's: once a few channels tell it from the others, every range (the attentions too) reads
    candidate 5, and the row costs fewer bits than without the update."""
    import torch

    from gsclab.fcgs_combined_reader import CombinedReader

    f, x, g = _combined_rows("geo", seed=3)
    f = {k: v.clone() for k, v in f.items()}
    x = f["v"][:, 5].clone()
    others = [k for k in range(64) if k != 5]
    f["v"][:, others] = x[:, None] + 4.0 * torch.sign(torch.rand(len(x), 63, 8, generator=g) - 0.5)
    f["top"][:, 0, 3] = torch.where((f["top"][:, 0] == 5).any(-1), f["top"][:, 0, 3], 5)            # candidate 5 is among the 16
    f["h"].fill_(0.3)
    f["A"].fill_(3.0)
    f["logw"].fill_(-2.7725887)
    for form in ("const", "net", "att"):
        r, plain = (CombinedReader("geo", form, True, post, seed=1) for post in (True, False))
        with torch.no_grad():
            got, off = r(f, x), plain(f)
            kernels = got[0][:, 6:, 3 + 16:]                                                         # the last block's averaged kernels
            assert torch.allclose(kernels, x[:, 6:, None].expand_as(kernels), atol=0.05)
            assert not torch.allclose(off[0][:, 6:, 3 + 16:], x[:, 6:, None].expand_as(kernels), atol=0.05)
            assert (r.bits(f, x)[:, 2:].sum(-1) < plain.bits(f, x)[:, 2:].sum(-1) - 1).all()


@pytest.mark.parametrize("stream,memory", [("fea", "S"), ("feq", "S"), ("geo", "S"), ("fea", "W"), ("geo", "W")])
def test_fcgs_scene_errors_features_of_every_memory(stream, memory, monkeypatch):
    """The features of M's head are fcgs_error_memory's to the bit; those of S's and W's heads read the candidates of the earlier
    parts where they are (symbols, errors, log sig: a brute-force lookup agrees), rows of stage 0 included (W: and candidates of the
    row's own stage), and carry the memory's own mixture."""
    import numpy as np
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_scene_memory as SM
    from gsclab import fcgs_window_memory as WM
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_combined_train import GAPS
    from gsclab.fcgs_memory import Positions, group_bits, group_slices

    monkeypatch.setattr(SE.ET, "PIECE", 30)
    d = _error_memory_rows(stream)
    given = (d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    a, b = EM.features(stream, d["col"], d["head"], *given), SE.features(stream, d["col"], d["head"], *given)
    assert a[0].keys() == b[0].keys() and all(torch.equal(a[0][k], b[0][k]) for k in a[0])
    assert all(torch.equal(x, y) for p, q in zip(a[1], b[1]) for x, y in zip(p, q))
    # the part of _error_memory_rows with 500 rows of an earlier part, rows of every stage
    g, col, q, live = d["g"], d["col"], d["q"], len(d["col"].live)
    n, channels, sym = 900, len(q), torch.round(d["x_all"] / q)
    pos = Positions(torch.rand(n, 3, generator=torch.Generator().manual_seed(4)), [0, 150, 300, 600, n])
    head = (SM.SceneMemoryHead if memory == "S" else WM.WindowMemoryHead)(stream, k=64, components=16, width=256, key_dim=64, heads=4, seed=7)
    head.sub_stages = 4
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
        head.logit_head[-1].bias.fill_(0.5)
    view = SM.BankView(torch.rand(500, 3, generator=g).double().numpy(), torch.randint(-5, 5, (500, channels), generator=g).to(torch.int16), workers=1)
    e_b, lk_b = torch.randn(500, live, generator=g).half(), torch.randn(500, live, generator=g).half()
    rows = np.arange(0, n, 5)
    k = len(rows)
    where = SE.positions(head, type("G", (), {"xyz": torch.from_numpy(pos.xyz)}), pos.cum, view)
    found = where.near(rows)
    offsets = where.offsets(rows, found)
    assert found["valid"].all() and (found["stage"] == 0).any() and found["bank"].any() and not found["bank"].all()
    dense, sparse = SE.KeptScene(), SE.KeptScene(np.unique(found["i"][found["bank"]]))
    dense.add(e_b[:200], lk_b[:200])
    dense.add(e_b[200:], lk_b[200:])
    sparse.add(e_b[sparse.rows], lk_b[sparse.rows])
    m = SE.read_rows(head, pos.cum)
    assert m == (600 if memory == "S" else n) and found["i"][~found["bank"]].max() < m
    kept = EM.Kept(m, live, "cpu")
    kept.write(slice(0, m), slice(None), torch.randn(m, live, generator=g), torch.zeros(m, live), torch.randn(m, live, generator=g))
    comps = [(sym[rows] * q + torch.randn(k, channels, generator=g) * q, (torch.rand(k, channels, generator=g) + 0.3) * q,
              torch.randn(k, channels, generator=g)) for _ in range(3 if stream == "geo" else 4)]
    ys = [torch.randn(k, 512, generator=g) for _ in EM.channel_groups(stream)]
    f, mem = SE.features(stream, col, head, comps, ys, d["x_all"], q, found, offsets, kept, view, dense)
    again, _ = SE.features(stream, col, head, comps, ys, d["x_all"], q, found, offsets, kept, view, sparse)
    assert all(torch.equal(v, again[key]) for key, v in f.items())
    for i in range(0, k, 17):
        for c in range(0, 64, 9):
            j, there = found["i"][i, c], found["bank"][i, c]
            assert torch.equal(f["v"][i, c], (view.steps[j] if there else sym[j])[col.live].float())
            assert torch.equal(f["e"][i, c], (e_b if there else kept.e)[j]) and torch.equal(f["lk"][i, c], (lk_b if there else kept.lk)[j])
            assert int(f["gap"][i, c]) == (3 if there else int(found["gap"][i, c]) - 1)
    assert f["stats"].shape[-1] == 7 and torch.equal(f["stats"][:, 0, 6] == 1, torch.as_tensor(found["stage"] == 0))
    own_stage = torch.as_tensor(np.searchsorted(pos.cum[1:4], found["i"], side="right") == found["stage"][:, None]) & ~torch.as_tensor(found["bank"])
    assert torch.equal(f["gap"] == 4, own_stage) and bool(own_stage.any()) == (memory == "W")
    with torch.no_grad():
        ref = head(ys, SM.scene_features(d["x_all"], q, found, offsets, "cpu", view), q)
    assert all(torch.equal(x, y) for p, o in zip(ref, mem) for x, y in zip(p, o))
    f, x = EM.unpack(EM.pack(f), "cpu"), sym[rows][:, col.live]
    for j, c in enumerate(group_slices(stream)):
        sub = [tuple(t[:, c].double() for t in comp) for comp in comps]
        want = group_bits(sym[rows][:, c].double() * q[c].double(), q[c].expand(k, -1).double(), sub, tuple(t.double() for t in mem[j]))[:, col.own[j]]
        assert (want - EM.mixture_bits(x[:, col.here[j]], *EM.model_mixture(f, j, col))).abs().max() < 2e-4
    r = CombinedReader(stream, "att", True, True, gaps=GAPS[memory], seed=1)
    bits = r.bits(f, x)
    bits.sum().backward()
    assert torch.isfinite(bits).all() and all(p.grad is not None and torch.isfinite(p.grad).all() for p in r.parameters())


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_combined_reader_covers_the_memory(stream):
    """A blind reader's mixture depends on nothing a memory gives; covering some rows leaves the others as they are; the features of
    rows without candidates have the shapes and types of the others', and a reader codes them as a blind one of the same weights does."""
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_combined_reader import CombinedReader, covered

    d = _error_memory_rows(stream, seed=9)
    f, _ = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    bare = SE.bare_features(d["col"], d["head"], d["comps"], d["ys"], d["q"])
    assert set(bare) == {*f, "bare"} and all(EM.pack(bare)[k].dtype == v.dtype and bare[k].shape == v.shape for k, v in EM.pack(f).items())
    assert all(torch.equal(bare[k], f[k]) for k in ("m", "ls", "lw", "y")) and torch.allclose(bare["h"], f["h"], rtol=1e-5)
    f, bare = (EM.unpack(EM.pack(v), "cpu") for v in (f, bare))
    x, g, n = d["x"], d["g"], len(d["x"])
    noise = {k: torch.randn(v.shape, generator=g) if v.is_floating_point() else torch.randint(0, 3, v.shape, generator=g)
             for k, v in f.items() if k not in ("m", "ls", "lw", "y", "h", "stats", "stage")}
    other = {**f, **noise, "stats": torch.cat([torch.randn(*f["stats"].shape[:2], 3, generator=g), f["stats"][..., 3:]], -1)}
    some = torch.arange(n) % 3 == 0
    part = covered(f, some)
    assert all(torch.equal(part[k][~some], f[k][~some]) and torch.equal(part[k][some], covered(f)[k][some]) for k in f)
    for form, past in (("const", True), ("net", True), ("att", False)):
        blind, sees = (CombinedReader(stream, form, True, False, seed=3, past=past, blind=b) for b in (True, False))
        with torch.no_grad():
            for a, b in zip(blind.parameters(), sees.parameters()):
                a.add_(0.05 * torch.randn(a.shape, generator=g))
                b.copy_(a)
            want = blind(f, x)
            assert all(torch.equal(a, b) for a, b in zip(want, blind(other, x)))
            assert want[2][..., want[2].shape[-1] - 16 - blind.U:].max() < 1e-4                # the memory's share
            stageless = {**f, "stats": torch.zeros_like(f["stats"]), "h": bare["h"]}
            assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(sees(bare, x), blind(stageless, x)))
            mixed = {k: torch.where(some.view(-1, *[1] * (v.dim() - 1)), bare[k], v) for k, v in {**f, "bare": torch.zeros(n)}.items()}
            got, seen, none = sees(mixed, x), sees(f, x), sees(bare, x)
            assert all(torch.equal(a[some], b[some]) and torch.equal(a[~some], c[~some]) for a, b, c in zip(got, none, seen))


@pytest.mark.parametrize("stream", ["feq", "geo"])
def test_fcgs_combined_reader_alone_reads_nothing_of_the_memory_s_head(stream):
    """Without E084's head (`alone`) the mixture depends on none of its outputs (weights, choice, width, share, their statistics), it does
    on the candidates; it starts from the nearest candidates, weighed by 1 / d^2, and its arm's name is read."""
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_combined_reader import CombinedReader, by_distance

    d = _error_memory_rows(stream, seed=11)
    f, _ = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, g, n = EM.unpack(EM.pack(f), "cpu"), d["x"], d["g"], len(d["x"])
    shown = by_distance(f)
    assert set(shown) == set(f) and all(shown[k].dtype == v.dtype and shown[k].shape == v.shape for k, v in f.items())
    d2 = torch.exp(f["logd"])
    assert (d2[:, 1:] >= d2[:, :-1]).all()                              # the nearest first
    w = 1 / d2
    assert torch.allclose(shown["lw_all"][:, 0].exp(), w / w.sum(-1, keepdim=True), rtol=1e-4)
    assert torch.allclose(shown["logw"][:, 0].exp(), w[:, :16] / w[:, :16].sum(-1, keepdim=True), rtol=1e-4)
    assert torch.equal(shown["stats"][..., 2:], f["stats"][..., 2:])
    noise = {k: torch.randn(f[k].shape, generator=g) for k in ("logw", "lw_all", "A", "h")}
    other = {**f, **noise, "top": torch.randint(0, 64, f["top"].shape, generator=g),
             "stats": torch.cat([torch.randn(*f["stats"].shape[:2], 2, generator=g), f["stats"][..., 2:]], -1)}
    for form in ("net", "att"):
        r = CombinedReader(stream, form, True, True, seed=3, past=True, block=1, alone=True)
        with torch.no_grad():
            for p in r.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=g))
            want = r(f, x)
            assert all(torch.equal(a, b) for a, b in zip(want, r(other, x)))
            assert not torch.equal(want[0], r({**f, "v": f["v"] + 1}, x)[0])
    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4}
    assert CT.reader_of("EPAD.att", stream, "M", 0, cfg).alone and not CT.reader_of("EPA.att", stream, "M", 0, cfg).alone


def test_fcgs_combined_reader_reads_the_decoded_colours():
    """The option `colour` of geo's head: it starts as the head without it, then its first block's weights follow the candidates' likeness
    in colour and its network the row's own colour; a covered row's likeness says nothing; the arm's letter K is for geo only."""
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab.fcgs_combined_reader import CombinedReader, covered

    f, x, g = _combined_rows("geo", seed=12)
    n = len(x)
    f.update(like=36 * torch.rand(n, 64, 4, generator=g) ** 3, hue=torch.randn(n, 48, generator=g).clamp(-3, 3))
    for form in ("const", "net", "att"):
        plain, r = (CombinedReader("geo", form, True, True, seed=5, past=True, block=1, colour=c) for c in (False, True))
        assert all(torch.equal(a, b) for a, b in zip(plain.parameters(), r.parameters())) or form != "const"
        with torch.no_grad():
            assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(plain(f, x), r(f, x))), form
            r.lin_like.fill_(0.5)
            near = {**f, "like": f["like"].clone()}
            near["like"][:, 3] = 0.0                                    # the fourth candidate has the row's colour
            s = r.candidates(f)
            a = r.so_far(r.evidence(f, s, r.mixture(f, s, r.by_group, wide=True), x, slice(None)), f=near)["S"]
            assert (a[:, 0, :, 3] >= a[:, 0].max(-1).values - 1e-4).all()                    # before the first block already
            assert not torch.equal(r(f, x)[2][:, 0], r(near, x)[2][:, 0])
            if form != "const":
                for p in r.net.parameters():                            # (its last layer starts at 0)
                    p.add_(0.05 * torch.randn(p.shape, generator=g))
                assert not torch.equal(r(f, x)[0], r({**f, "hue": f["hue"].flip(0)}, x)[0])
    hidden = covered(f, torch.arange(n) % 2 == 0)
    assert (hidden["like"][::2] == 0).all() and torch.equal(hidden["like"][1::2], f["like"][1::2]) and torch.equal(hidden["hue"], f["hue"])
    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4}
    assert CT.reader_of("EPADK.net", "geo", "M", 0, cfg).colour and not CT.reader_of("EPADK.net", "feq", "M", 0, cfg).colour
    assert CT.reader_of("FAK.net", "geo", "M", 0, cfg).blind and not CT.reader_of("EPA.net", "geo", "M", 0, cfg).colour


@pytest.mark.parametrize("stream", ["fea", "geo"])
def test_fcgs_combined_reader_reads_the_lie_of_the_positions(stream):
    """The option `around`: it starts as the head without it; then its first block's weights follow what a candidate has in common with the row,
    geo's candidates move with the difference in length, the network reads the row's own surroundings; a covered row keeps those only."""
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab.fcgs_combined_reader import MOVE, CombinedReader, covered

    f, x, g = _combined_rows(stream, seed=12)
    n = len(x)
    f.update(lay=torch.randn(n, 24, generator=g), apart=torch.cat([torch.randn(n, 64, 6, generator=g), torch.rand(n, 64, 4, generator=g)], -1))
    for form in ("const", "net", "att"):
        plain, r = (CombinedReader(stream, form, True, True, seed=5, past=True, block=1, around=c) for c in (False, True))
        with torch.no_grad():
            assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(plain(f, x), r(f, x))), form
            r.lin_apart[..., 12] = 5.0                                  # the likeness of the normals
            near = {**f, "apart": f["apart"].clone()}
            near["apart"][..., 6] *= 0.5
            near["apart"][:, 3, 6] = 1.0                                # the fourth candidate's normal is the row's
            s = r.candidates(f)
            a = r.so_far(r.evidence(f, s, r.mixture(f, s, r.by_group, wide=True), x, slice(None)), f=near)["S"]
            assert (a[:, 0, :, 3] >= a[:, 0].max(-1).values - 1e-4).all()                    # before the first block already
            assert not torch.equal(r(f, x)[2][:, 0], r(near, x)[2][:, 0])
            assert hasattr(r, "lin_move") == (stream == "geo")
            if stream == "geo":
                r.lin_move[1, 0] = 0.3                                  # the first scale grows with the distance to the 4th neighbour
                moved = r.shown(f)["v"] - f["v"]
                assert torch.allclose(moved[:, :, 1], 0.3 * MOVE * f["apart"][:, :, 0], atol=1e-4) and (moved[:, :, [0, 2, 3, 4, 5, 6, 7]] == 0).all()
                assert any(p is r.lin_move for p in r.constants())
            if form != "const":
                for p in r.net.parameters():                            # (its last layer starts at 0)
                    p.add_(0.05 * torch.randn(p.shape, generator=g))
                assert not torch.equal(r(f, x)[0], r({**f, "lay": f["lay"].flip(0)}, x)[0])
            if form == "att":
                r.lin_apart.zero_()
                before = r(f, x)[0]
                r.key[0].weight[:, -10:] = 0.3                          # the attentions see it too
                assert not torch.equal(before, r(f, x)[0]) and r.key[0].in_features == 20
    hidden = covered(f, torch.arange(n) % 2 == 0)
    assert (hidden["apart"][::2] == 0).all() and torch.equal(hidden["apart"][1::2], f["apart"][1::2]) and torch.equal(hidden["lay"], f["lay"])
    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4}
    full, blind = CT.reader_of("EPADKG.net", stream, "R", 0, cfg), CT.reader_of("FAKG.net", stream, "R", 0, cfg)
    assert full.around and full.post and full.past and full.alone and full.colour == (stream == "geo") and blind.around and blind.blind and not blind.post
    assert not CT.reader_of("EPADK.net", stream, "R", 0, cfg).around and not full.local
    told = CT.reader_of("EPADKGL.net", stream, "R", 0, cfg)
    assert told.local and told.around and told.post and told.past and told.alone and told.colour == full.colour and CT.reader_of("EPADKL.net", stream, "R", 0, cfg).local
    per = CT.readers_of(["EPADKG.net", "EPADG.net", "EPADK.net"], "R", 0, cfg)
    assert per["EPADKG.net"]["fea"] is per["EPADG.net"]["fea"] and per["EPADKG.net"]["geo"] is not per["EPADG.net"]["geo"]
    assert per["EPADKG.net"]["fea"] is not per["EPADK.net"]["fea"]


def test_fcgs_sites_against_e074_s_numbers_and_plain_loops():
    """A part's surroundings are E074's 24 numbers (its positions as G-PCC gives them back, in prepare's order); a candidate's ten, number by
    number, of the part's rows and of the earlier parts' rows of the stream."""
    import numpy as np
    import torch

    from gsclab import fcgs_geo as FG
    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_sites as SI

    g = torch.Generator().manual_seed(5)
    made, parts = [torch.randn(k, 3, generator=g) * torch.tensor([4.0, 1.0, 0.2]) + 7 for k in (300, 500)], []
    for xyz in made:
        grid, pos, lo, hi = FG.voxels(xyz)
        parts.append(SE.part_sites(xyz))
        want = FG.geometry(grid, pos, lo, hi, threads=1)
        assert parts[-1]["own"].dtype == torch.float16 and torch.allclose(parts[-1]["own"].float(), want, atol=5e-3)
        assert np.array_equal(parts[-1]["world"].numpy(), pos.astype(np.float64))
        SE.same_places(parts[-1], (pos.astype(np.float64),))
        with pytest.raises(AssertionError):
            SE.same_places(parts[-1], (pos[::-1].astype(np.float64),))
    few = SI.sites(made[0][:9].numpy())                                 # fewer than 17 Gaussians
    assert all(torch.isfinite(v).all() for v in few.values()) and few["own"].shape == (9, 24)
    masks = [torch.rand(len(x), generator=g) < 0.6 for x in made]
    around = SI.Around(parts, masks, "cpu")
    own, before = (torch.nonzero(m)[:, 0] for m in masks[::-1])         # the stream's rows of this part and of the one before
    n = 30
    bank = torch.rand(n, 64, generator=g).numpy() < 0.3
    i = np.where(bank, torch.randint(0, len(before), (n, 64), generator=g).numpy(), torch.randint(0, len(own), (n, 64), generator=g).numpy())
    rows = torch.randperm(len(own), generator=g)[:n]
    SI.CHUNK, chunk = 16, SI.CHUNK
    try:
        got, none = around.cues(rows, {"i": i, "bank": bank}), around.cues(rows, None)
        alone = SI.Around(parts[1:], masks[1:], "cpu").cues(rows, {"i": np.where(bank, 0, i)})
    finally:
        SI.CHUNK = chunk
    assert torch.equal(got["lay"], parts[1]["own"][own[rows]]) and torch.equal(none["lay"], got["lay"]) and (none["apart"] == 0).all()
    same = torch.from_numpy(~bank)
    assert torch.equal(alone["apart"][same], got["apart"][same])
    lengths = []                                                        # the six lengths, again
    for p in parts:
        world = p["world"].numpy()
        dist = np.sqrt(((world[:, None] - world[None]) ** 2).sum(-1))
        dist = np.sort(dist, 1)[:, 1:17]
        order = np.argsort(((world[:, None] - world[None]) ** 2).sum(-1), 1, kind="stable")[:, 1:17]
        ev = np.stack([np.linalg.eigvalsh(np.cov(world[o].T, bias=True)) for o in order])
        lengths.append(np.concatenate([np.log(dist[:, [3, 15]]), 0.5 * np.log((dist[:, :3] ** 2).mean(1, keepdims=True)), 0.5 * np.log(ev)], 1))
    for a in range(0, n, 5):
        r = int(own[rows[a]])
        for k in range(0, 64, 7):
            q, c = (0, int(before[i[a, k]])) if bank[a, k] else (1, int(own[i[a, k]]))
            want = np.clip(lengths[1][r] - lengths[q][c], -4, 4)
            assert np.allclose(got["apart"][a, k, :6].float().numpy(), want, atol=5e-3), (a, k)
            mine, other = ({key: v[at].double().numpy() for key, v in p.items() if key in ("normal", "main", "world")} for p, at in ((parts[1], r), (parts[q], c)))
            d = other["world"] - mine["world"]
            far = max((d ** 2).sum(), 1e-30)
            want = [(mine["normal"] @ other["normal"]) ** 2, (mine["main"] @ other["main"]) ** 2, (d @ mine["normal"]) ** 2 / far, (d @ other["normal"]) ** 2 / far]
            assert np.allclose(got["apart"][a, k, 6:].float().numpy(), np.clip(want, 0, 1), atol=2e-3), (a, k)


def test_fcgs_combined_reader_picks_the_copies_after_the_update():
    """`pick`: a block copies the 16 likeliest of the 64 candidates given the row's symbols before it; a source outside the memory's own
    16 is copied once the row has shown it; the first block, which knows nothing, keeps the 16 of the largest weights."""
    import torch

    from gsclab.fcgs_combined_reader import CombinedReader

    f, x, g = _combined_rows("geo", seed=14)
    n = len(x)
    outside = [next(k for k in range(64) if k not in f["top"][i, 0].tolist()) for i in range(n)]
    f["v"] = f["v"].clone()
    f["v"][torch.arange(n), torch.tensor(outside)] = x                              # the row's true source
    with torch.no_grad():
        old, new = (CombinedReader("geo", "const", True, True, block=1, pick=p) for p in (False, True))
        for r in (old, new):
            r.temper.fill_(1.0)
        a, b = old.bits(f, x), new.bits(f, x)
        assert (a[:, 0] - b[:, 0]).abs().max() < 0.1                                # (M's 16 are the 16 of the largest weights, but for ties)
        assert b[:, 4:].mean() < a[:, 4:].mean() - 0.3
        same = torch.topk(f["lw_all"][:, 0], 16).indices.sort(-1).values == f["top"][:, 0].long().sort(-1).values
        assert same.float().mean() > 0.95


def test_fcgs_colours_cues_against_plain_loops():
    """The likeness and the hue of a few rows, number by number; candidates of the part and of the earlier parts. The colours' unit is
    the step of feq's quantiser in FCGS's network of lambda 4e-4."""
    import numpy as np
    import torch

    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_colours as CO

    g = torch.Generator().manual_seed(1)
    ad = torch.load(fb.FCGS_ROOT / "checkpoints" / "checkpoint_0.0004.pkl", map_location="cpu", weights_only=True)["ad_fe"].float()
    assert CO.STEP == float((0.001 * ad[0, 0] + ad[0, 1]) * (1 + torch.tanh(ad[0, 2])))            # (FCGS's Q_fe: 0.001)
    parts = [torch.randn(k, 48, generator=g) for k in (90, 70, 400)]
    steps = [CO.in_steps(p, "cpu") for p in parts]
    assert steps[0].dtype == torch.float16 and torch.allclose(steps[0].float(), parts[0] / CO.STEP, rtol=2e-3, atol=1e-3)
    tints = CO.Tints(steps[2], steps[:2])
    n = 40
    bank = torch.rand(n, 64, generator=g).numpy() < 0.3
    i = np.where(bank, torch.randint(0, 160, (n, 64), generator=g).numpy(), torch.randint(0, 400, (n, 64), generator=g).numpy())
    rows = torch.randperm(400, generator=g)[:n]
    CO.CHUNK, chunk = 16, CO.CHUNK
    try:
        got = tints.cues(rows, {"i": i, "bank": bank})
        alone = CO.Tints(steps[2]).cues(rows, {"i": np.where(bank, 0, i)})
        none = tints.cues(rows, None)
    finally:
        CO.CHUNK = chunk
    earlier, starts = torch.cat(steps[:2]).float(), (0, 3, 12, 27, 48)
    for a in range(0, n, 7):
        own = steps[2][rows[a]].float()
        assert torch.allclose(got["hue"][a].float(), (own / tints.scale).clamp(-3, 3), atol=2e-3)
        for k in range(0, 64, 5):
            other = earlier[i[a, k]] if bank[a, k] else steps[2][i[a, k]].float()
            for d in range(4):
                sq = [min(float((own[c] - other[c]) / CO.SCALE[c]) ** 2, 36.0) for c in range(starts[d], starts[d + 1])]
                assert abs(float(got["like"][a, k, d]) - sum(sq) / len(sq)) < 0.02
    same = torch.from_numpy(~bank)
    assert torch.equal(alone["like"][same], got["like"][same]) and (none["like"] == 0).all() and torch.equal(none["hue"], got["hue"])


def test_fcgs_passes_give_the_whole_batch_s_gradients():
    """A batch a part of its rows at a time (gsclab.fcgs_passes): the bits a row and the clipped gradients of the whole batch at once, step
    after step (nothing is left of the step before); on a card also as captured graphs, with the same bits as without."""
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_passes import Passes

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}}
    whole = {}
    for i, s in enumerate(EM.STREAMS):
        d = _error_memory_rows(s, seed=31 + i)
        f, _ = EM.features(s, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
        whole[s] = {**EM.pack(f), "x": d["x"]}
    rows = len(whole["geo"]["x"])
    whole["geo"].update(like=torch.rand(rows, 64, 4).half(), hue=torch.randn(rows, 48).half())
    n = min(len(v["x"]) for v in whole.values()) // 2 // 8 * 8
    batches = [{s: {k: v[i * n: (i + 1) * n] for k, v in f.items()} for s, f in whole.items()} for i in range(2)]
    arms = ("EPA.net", "FA.net", "CPA.att", "EPAK.net", "EPAKL.att")

    def made(device):
        return {a: {s: CT.reader_of(a, s, "M", 0, cfg).to(device) for s in EM.STREAMS} for a in arms}

    want_of, got_of = made("cpu"), made("cpu")
    passes = Passes(got_of, n, n // 4, 1.0, "cpu", True)                       # (graphs are for a card only)
    for batch in (batches[0], batches[1], batches[1]):
        got = passes(batch)
        want = []
        for s in EM.STREAMS:
            f, x = EM.unpack({k: v for k, v in batch[s].items() if k != "x"}, "cpu"), batch[s]["x"].float()
            for a in arms:
                r = want_of[a][s]
                r.zero_grad(set_to_none=True)
                loss = r.bits(f, x).sum() / n
                loss.backward()
                torch.nn.utils.clip_grad_norm_(r.parameters(), 1.0)
                want.append(loss.detach())
                for (name, p), q in zip(r.named_parameters(), got_of[a][s].parameters()):
                    assert torch.allclose(p.grad, q.grad, atol=2e-6, rtol=1e-3), (a, s, name)
        assert torch.allclose(got, torch.stack(want), rtol=1e-5)
    # arms that are the same head on a stream share its reader: one pass, one gradient, one clipping, the same numbers for both
    shared = CT.readers_of(list(arms), "M", 0, cfg)
    assert all((shared["EPA.net"][s] is shared["EPAK.net"][s]) == (s != "geo") for s in EM.STREAMS) and shared["EPA.net"]["feq"] is not shared["FA.net"]["feq"]
    apart, together = Passes(made("cpu"), n, n // 2, 1.0, "cpu", False), Passes(shared, n, n // 2, 1.0, "cpu", False)
    assert len(together.params) < len(apart.params)
    for batch in batches:
        assert torch.equal(apart(batch), together(batch))
    for a in arms:
        for s in EM.STREAMS:
            assert all(torch.equal(p.grad, q.grad) for p, q in zip(apart.readers[a][s].parameters(), shared[a][s].parameters()))
    # a row with a number that is not finite: the readers that read it learn nothing from the step and are counted, the others go on as without it
    assert not any(together.lost_of())
    fine, broken = together(batches[0]).clone(), {s: dict(f) for s, f in batches[0].items()}
    grads = {(a, s): [p.grad.clone() for p in shared[a][s].parameters()] for a in arms for s in EM.STREAMS}
    broken["geo"]["hue"] = broken["geo"]["hue"].clone()
    broken["geo"]["hue"][3] = float("nan")
    for (a, s), was, now, lost in zip([(a, s) for s in EM.STREAMS for a in arms], fine, together(broken), together.lost_of()):
        hit = s == "geo" and "K" in a
        assert lost == (2 if hit else 0) and torch.isfinite(now) and (now == was) != hit, (a, s, lost)              # (one of the two passes, and the step)
        assert all(torch.equal(p.grad, torch.zeros_like(g) if hit else g) for p, g in zip(shared[a][s].parameters(), grads[a, s])), (a, s)
    if not torch.cuda.is_available():
        return
    readers = {graphs: made("cuda") for graphs in (False, True)}
    both = {graphs: Passes(r, n, n // 4, 1.0, "cuda", graphs) for graphs, r in readers.items()}
    for batch in (batches[0], batches[1], batches[0]):
        a, b = (both[graphs](batch) for graphs in (False, True))
        assert torch.equal(a, b)
        assert all(torch.equal(p.grad, q.grad) for p, q in zip(both[False].params, both[True].params))
        for p in (*both[False].params, *both[True].params):
            p.data.add_(p.grad, alpha=-0.01)


@pytest.mark.parametrize("stream,block", [("feq", None), ("feq", 1), ("fea", 1), ("geo", 1)])
def test_fcgs_scene_errors_block_files_are_the_posterior_coder_s(stream, block):
    """A reader that goes block by block is counted as fcgs_posterior.GroupCounter counts E086's blocks: per channel group one file with
    one head, in it the runs of the channels that never move, under the memory's mixture, then those of each block, over all the
    pieces of rows the file holds; rows for which the reader has no mixture of its own are coded a whole group at once."""
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_memory_train as T
    from gsclab import fcgs_posterior as PO
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_coded_sizes import Sizes
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_dict import CODER_CHUNK
    from gsclab.fcgs_memory import group_slices
    from gsclab.fcgs_passes import answer

    d = _error_memory_rows(stream, seed=5)
    col, q, comps, n = d["col"], d["q"], d["comps"], len(d["rows"])
    f, mem = EM.features(stream, col, d["head"], comps, d["ys"], d["x_all"], q, d["found"], d["offsets"], d["kept"])
    f, x = EM.unpack(EM.pack(f), "cpu"), d["x_all"][d["rows"]]
    r = CombinedReader(stream, "const", True, True, seed=2, block=block)
    assert r.blocked and not CombinedReader(stream, "const", True, False, block=block).blocked
    with torch.no_grad():
        whole = r(f, d["x"])
        _, edges = answer(r, f, d["x"], q[col.live])
    sizes = Sizes(CODER_CHUNK)
    files, qs = SE.BlockFiles(sizes, stream, col, q, {"a": r, "b": r}, 4 * SE.ET.PIECE), q.expand(n, -1)
    pieces = [slice(a, min(a + 200, n)) for a in range(0, n, 200)]
    for at in pieces:                                                   # one stage: one file, counted twice for the one reader that is asked
        files.add(1, x[at], [tuple(t[at] for t in c) for c in comps], [tuple(t[at] for t in m) for m in mem], {"a": edges[:, at]}, ("a",), ("", "again"))
    assert not sizes.held
    first = slice(0, 100)
    files.add(2, x[first], [tuple(t[first] for t in c) for c in comps], [tuple(t[first] for t in m) for m in mem], {}, ("a", "b"))
    blocks, there = torch.cat(sizes.held), dict(sizes.bits)
    files.write()
    rest = sizes.held[-len(col.here):]
    held, bits = [], 0
    for j, c in enumerate(group_slices(stream)):
        columns = torch.arange(len(q))[c]
        counter = PO.GroupCounter(x[:, c], qs[:, c])
        still = torch.tensor([k for k in range(len(columns)) if k not in col.own[j].tolist()], dtype=torch.long)
        if len(still):
            lists = T.mixture_lists([tuple(t[:, c] for t in one) for one in comps], mem[j])
            lists = tuple([t.view(n, -1)[:, still].reshape(-1) for t in one] for one in lists)
            counter.block(still, x[:, columns[still]], qs[:, columns[still]], lists)
        for b, k in enumerate(r.by_block.group.tolist()):
            if k == j:
                here = r.by_block.here[b]
                unit = q[col.live[here]][:, None]
                lists = tuple([t[..., k].reshape(-1) for k in range(t.shape[-1])]
                              for t in (whole[0][:, here] * unit, whole[1][:, here] * unit, whole[2][:, here]))
                counter.block(here, x[:, col.live[here]], qs[:, col.live[here]], lists)
        held += counter.sizes.held
        bits += counter.sizes.bits[""] + 96 * (1 - counter.files)
    assert torch.equal(torch.cat(held), blocks) and there == {("", "a"): bits, ("again", "a"): bits}
    for j, c in enumerate(group_slices(stream)):                        # the second stage's file: the memory's own mixture
        counter = PO.GroupCounter(x[first][:, c], qs[first][:, c])
        counter.block(c, x[first][:, c], qs[first][:, c], T.mixture_lists([tuple(t[first][:, c] for t in one) for one in comps], tuple(t[first] for t in mem[j])))
        assert len(counter.sizes.held) == 1 and torch.equal(counter.sizes.held[0], rest[j])
        bits += counter.sizes.bits[""] + 96 * (1 - counter.files)
    assert sizes.bits["", "a"] == bits and sizes.bits["", "b"] == bits - there["", "a"] and sizes.bits["again", "a"] == there["", "a"]


def test_fcgs_reach_candidates_are_the_nearest_of_everything_decoded_before():
    """A Reach's sub-stages start at the files' ends, where the part's decoded rows have grown by an eighth, and at every stage; a row's
    candidates are the 64 nearest of the rows before its sub-stage and of the earlier parts' (against brute force)."""
    import numpy as np
    import torch

    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_scene_memory as SM
    from gsclab import fcgs_window_memory as WM

    cum, chunk = [0, 1000, 2100, 4000, 7000], 128
    reach = SE.Reach("geo", chunk=chunk)
    starts = reach.starts(cum)
    assert starts[0] == 0 and set(cum[1:4]) <= set(starts.tolist()) and (np.diff(starts) > 0).all()
    for a, b in zip(starts[1:-1], starts[2:]):
        lo = max(c for c in cum if c <= b)
        assert (b - lo) % chunk == 0                                                               # a file's end
        assert b == lo or (b >= 1.125 * a and (b - chunk < 1.125 * a or b - chunk <= lo))          # the first one far enough
    assert starts[1] == chunk and SE.Reach("geo", grow=None).starts(cum).tolist() == [0, 1000, 2100, 4000]
    g = np.random.default_rng(3)
    xyz, bank = g.random((7000, 3)), g.random((3000, 3))

    class Rows:
        pass

    grids = Rows()
    grids.xyz = torch.from_numpy(xyz)
    rows = np.sort(g.permutation(7000)[:400])
    for view in (None, SM.BankView(bank, torch.zeros(3000, 8, dtype=torch.int16))):
        pos = SE.positions(reach, grids, cum, view)
        found = pos.near(rows, 64)
        before = starts[np.searchsorted(starts, rows, side="right") - 1]
        assert (found["valid"] == ((before >= 64) | (view is not None))).all()
        for n, (row, end) in enumerate(zip(rows, before)):
            if not found["valid"][n]:
                continue
            own = ((xyz[:end] - xyz[row]) ** 2).sum(-1)
            every = np.concatenate([own, ((bank - xyz[row]) ** 2).sum(-1)]) if view is not None else own
            assert np.allclose(np.sort(every)[:64], found["d2"][n], rtol=1e-9, atol=1e-15)
            i, b = found["i"][n], found["bank"][n]
            assert (i[~b] < end).all() and (b.any() if view is not None and end < 1000 else True)
            stage = np.searchsorted(cum[1:4], row, side="right")
            gap = stage - np.searchsorted(cum[1:4], i, side="right")
            assert (found["gap"][n] == np.where(b, SM.BANK_GAP + 1, np.where(gap == 0, WM.OWN_GAP + 1, gap))).all()
    assert SE.of_scene(reach) and SE.of_window(reach) and not SE.of_window(SE.Reach("geo", grow=None)) and not SE.of_scene(SE.Reach("geo", bank=False))


def test_fcgs_reach_looks_in_the_real_space():
    """With `real` the candidates are the nearest in the scene, whatever the axes' spreads and however far out (against brute force over the
    part's rows and an earlier part's); without it, as before, in FCGS's frame, which finds others. A stream's rows are its own."""
    import types

    import numpy as np
    import torch

    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_scene_memory as SM

    g = np.random.default_rng(5)
    spread, cum, chunk = np.array([5.0, 1.0, 0.4]), [0, 700, 1400, 2800, 4200], 128
    world, earlier = (g.standard_t(3, (n, 3)) * spread + 7 for n in (6000, 2500))                  # (heavy tails: some beyond the box)
    lower, upper = world.mean(0) - 3 * world.std(0), world.mean(0) + 3 * world.std(0)
    frame, side = (world, lower, upper), np.prod(upper - lower) ** (1 / 3)
    norm = torch.from_numpy(SM.to_frame(world, lower, upper).astype(np.float32))
    mine = torch.from_numpy(np.sort(g.permutation(6000)[:4200]))
    sel = torch.zeros(6000, dtype=torch.bool)
    sel[mine] = True
    grids, own = types.SimpleNamespace(xyz=norm[sel], sel=sel), world[sel.numpy()]
    bank = SM.Bank()
    assert SE.bank_view(SE.Reach("fea", real=True), bank, frame) is None
    bank.add(earlier, torch.ones(2500, 256), torch.ones(256))
    rows, found = np.sort(g.permutation(4200)[:300]), {}
    for real in (True, False):
        reach = SE.Reach("fea", chunk=chunk, real=real)
        view = SE.bank_view(reach, bank, frame)
        pos = SE.positions(reach, grids, cum, view, frame)
        f = found[real] = pos.near(rows, 64)
        before = reach.starts(cum)[np.searchsorted(reach.starts(cum), rows, side="right") - 1]
        where = (lambda w: (w - (lower + upper) / 2) / side) if real else (lambda w: np.clip((w - lower) / (upper - lower), 0, 1))
        a, b = where(own), where(earlier)
        for n, (row, end) in enumerate(zip(rows, before)):
            d = np.concatenate([((a[:end] - a[row]) ** 2).sum(-1), ((b - a[row]) ** 2).sum(-1)])
            assert np.allclose(np.sort(d)[:64], f["d2"][n], rtol=1e-3, atol=1e-9), (real, n)
            there = np.where(f["bank"][n], end + f["i"][n], f["i"][n])
            assert np.allclose(d[there], f["d2"][n], rtol=1e-3, atol=1e-9)
        off = pos.offsets(rows, f)
        assert np.allclose((off ** 2).sum(-1), f["d2"], rtol=1e-9, atol=1e-15)
        assert np.abs(off).max() < 1 or real                            # (nothing is cut in the scene)
    true = [np.linalg.norm(np.where(f["bank"][..., None], earlier[np.where(f["bank"], f["i"], 0)], own[np.where(f["bank"], 0, f["i"])]) - own[rows][:, None], axis=-1)
            for f in (found[True], found[False])]
    assert (np.sort(true[0], 1) <= np.sort(true[1], 1) + 1e-6).all() and true[0].mean() < 0.95 * true[1].mean()
    assert np.allclose(np.exp(np.log(SE.real_frame(upper, lower, upper) - SE.real_frame(lower, lower, upper)).mean()), 1)


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_reach_gives_what_a_reader_without_the_head_reads(stream):
    """Over the same candidates a Reach (no head) and E084's M give a reader without the memory's head (`alone`) the same features, the
    statistics' fourth stage aside, and the coder FM's mixture for the channels that never move."""
    import numpy as np
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_combined_reader import CombinedReader, by_distance

    d = _error_memory_rows(stream)
    a, _ = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    found = {**d["found"], "bank": np.zeros(d["found"]["i"].shape, dtype=bool)}
    b, mem = SE.features(stream, d["col"], SE.Reach(stream), d["comps"], d["ys"], d["x_all"], d["q"], found, d["offsets"], d["kept"])
    assert mem == [None] * len(d["ys"])
    x, y = by_distance(a), by_distance(b)
    assert x.keys() == y.keys()
    for k in x:
        if k == "stats":
            assert torch.equal(x[k], y[k][..., :6]) and not y[k][..., 6].any()
        else:
            assert torch.equal(x[k], y[k]), k
    f3, f5 = (EM.unpack(EM.pack(f), "cpu") for f in (a, b))
    for j, here in enumerate(d["col"].here):                            # read as a memory with a head it is FM
        fm, own = (EM.mixture_bits(d["x"][:, here], *EM.model_mixture(f5, j, d["col"], memory)) for memory in (False, True))
        assert torch.allclose(fm, own, atol=1e-4)
    three = CombinedReader(stream, "att", True, True, past=True, block=1, alone=True, seed=2)
    five = CombinedReader(stream, "att", True, True, gaps=5, past=True, block=1, alone=True, seed=2)
    with torch.no_grad():
        for name, q in five.named_parameters():                         # the same head but for the inputs only more gaps have
            old = dict(three.named_parameters())[name]
            q.zero_()
            if name == "net.0.weight":                                  # the statistics' last column, stage 0, comes before the own numbers
                at = old.shape[1] - 4 - 32
                q[:, :at], q[:, at + 1:] = old[:, :at], old[:, at:]
            else:
                q[tuple(slice(0, k) for k in old.shape)] = old
        assert torch.allclose(three.bits(f3, d["x"]), five.bits(f5, d["x"]), rtol=1e-5, atol=1e-5)
        bare = SE.bare_features(d["col"], SE.Reach(stream), d["comps"], d["ys"], d["q"])
        assert bare["stats"].shape[-1] == 7 and bare["bare"].all() and torch.isfinite(five.bits(EM.unpack(EM.pack(bare), "cpu"), d["x"])).all()


def test_fcgs_lean_prepares_the_same_part(monkeypatch):
    """A part prepared piece by piece with its latents on the CPU is fcgs_entropy.prepare's to the bit, every tensor: parts of several
    pieces, of one, without feq rows and without fea rows, and values that FCGS's clamp cuts (the original does them). FCGS's own
    quantize and normalize_xyz on a stand-in with networks of its shapes; its sort (a tool on the GPU) is a permutation here."""
    import types

    import torch

    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_entropy as fe
    from gsclab import fcgs_lean as lean
    from gsclab import fcgs_memory_train as T

    fm = fb.fcgs()

    def net(*sizes):
        layers = [m for a, b in zip(sizes, sizes[1:]) for m in (torch.nn.Linear(a, b), torch.nn.LeakyReLU(inplace=True))]
        return torch.nn.Sequential(*layers[:-1])

    torch.manual_seed(0)

    class Model(torch.nn.Module):
        quantize, clamp = fm.FCGS.quantize, fm.FCGS.clamp

        def __init__(self, bias, spread):
            super().__init__()
            self.Q, self.Q_fe, self.Q_op, self.Q_sc, self.Q_ro, self.norm_radius = 1, 0.05, 0.1, 0.02, 0.01, 3
            for k in ("fe", "op", "sc", "ro"):
                setattr(self, f"ad_{k}", torch.nn.Parameter(torch.tensor([[1.1, 0.003, 0.2]])))
            inner, self.bias, self.spread = net(56, 16, 1), bias, spread
            self.Encoder_mask = lambda x: torch.sigmoid(inner(x)) + self.bias
            self.fea_net = net(56, 32, 256)
            self.Encoder_fea = lambda x: self.fea_net(x) * self.spread
            self.Encoder_fea_hyp, self.Encoder_feq_hyp, self.Encoder_geo_hyp = net(256, 128, 64), net(48, 24, 24), net(8, 16, 16)
            self.Decoder_fea, self.head_f_dc, self.head_f_rst = net(256, 32), net(32, 3), net(32, 45)
            self.freq_enc = lambda x: torch.cat([torch.sin(x * k) for k in range(1, 10)], -1)

    def sort(xyz, fea):
        order = torch.argsort(xyz[:, 0])
        return xyz[order], fea[order]

    given = types.SimpleNamespace(sorted_orig_voxels=sort, normalize_xyz=fm.normalize_xyz)
    for module in (fe, lean):
        monkeypatch.setattr(module, "fcgs", lambda: given)
        monkeypatch.setattr(module, "NET_CHUNK", 7)
    g, seen, whole = torch.Generator().manual_seed(5), set(), lean._prepared
    for n in (5, 50):
        xyz, fea = torch.randn(n, 3, generator=g), torch.randn(n, 56, generator=g) * 2
        for bias, spread in ((-0.48, 20.0), (1.0, 20.0), (-9.0, 20.0), (-0.48, 3e4)):
            model = Model(bias, spread)
            with torch.no_grad():
                want = fe.prepare(model, xyz, fea)
                got = lean.prepared(model, xyz, fea, "cpu")
                try:
                    whole(model, xyz, fea, "cpu")
                    clamped = False
                except lean.Clamped:
                    clamped = True
            assert want.keys() == got.keys()
            for k, v in want.items():
                if torch.is_tensor(v):
                    assert v.dtype == got[k].dtype and v.shape == got[k].shape and torch.equal(v, got[k]), (k, n, bias, spread)
                else:
                    assert v == got[k], k
            assert set(T.parked(want)) == set(got)
            seen.add((n, want["kn"][-1] == 0, want["tn"][-1] == 0, clamped))
    assert {(50, False, False, False), (50, False, True, False), (50, True, False, False), (50, False, False, True)} <= seen


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_lean_rows_are_the_tensor_s(stream):
    """OnCall and Some give the rows and columns that indexing the tensor gives, and a memory without a head reads the same candidates
    through them (of the part and of the earlier ones) as from the whole tensors."""
    import numpy as np
    import torch

    from gsclab import fcgs_lean as lean
    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_scene_memory as SM

    d = _error_memory_rows(stream)
    x, g, live = d["x_all"], d["g"], d["col"].live
    on = lean.OnCall(x, "cpu")
    rows = torch.randint(0, len(x), (40, 64), generator=g)
    assert len(on) == len(x) and on.shape == x.shape and torch.equal(on[rows], x[rows]) and torch.equal(on[3:90], x[3:90])
    assert on.new_zeros(0, 48).shape == (0, 48)
    for some in (lean.Some(on, live), lean.Some(x, live)):
        assert torch.equal(some[rows], x[rows][..., live]) and torch.equal(some[rows[0]], x[rows[0]][:, live])
    n = len(d["ys"][0])
    view = SM.BankView(torch.rand(500, 3, generator=g).double().numpy(), torch.randint(-5, 5, (500, x.shape[1]), generator=g).to(torch.int16), workers=1)
    bank = torch.rand(n, 64, generator=g).numpy() < 0.3
    found = {**d["found"], "bank": bank, "i": np.where(bank, d["found"]["i"] % 500, d["found"]["i"])}
    want = torch.round(SM.scene_features(x, d["q"], found, d["offsets"], "cpu", view)["steps"][:, :, live])
    head, record = SE.Reach(stream), SE.KeptScene()
    record.add(torch.randn(500, len(live), generator=g), torch.randn(500, len(live), generator=g))
    for symbols in (x, on):
        f, _ = SE.features(stream, d["col"], head, d["comps"], d["ys"], symbols, d["q"], found, d["offsets"], d["kept"], view, record)
        assert torch.equal(f["v"], want)


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_lean_view_gives_a_stream_its_rows(stream):
    """What Grids, _rows and Stream ask of a parked part is the same through the lean view as through fcgs_memory_train's, for a part with
    rows of the stream and for one without; the lean one puts whole on the card only what the grids are built from, and one row of steps."""
    import torch

    from gsclab import fcgs_lean as lean
    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_dict import _stream_tensors

    g = torch.Generator().manual_seed(1)
    for n, n_fea in ((60, 25), (60, 0), (60, 60)):
        n_feq = n - n_fea
        mask = torch.randperm(n, generator=g) < n_fea
        p = {"n": n, "norm_xyz": torch.rand(n, 3, generator=g), "freq": torch.rand(n, 27, generator=g), "mask_fea": mask, "mask_feq": ~mask,
             "lat_q": torch.randn(n_fea, 256, generator=g), "lat_hyp_q": torch.randn(n_fea, 64, generator=g), "fe_final": torch.randn(n, 48, generator=g),
             "fe_q": torch.randn(n_feq, 48, generator=g), "fe_hyp_q": torch.randn(n_feq, 24, generator=g), "q_fe": torch.rand(1, 1, generator=g).repeat(n_feq, 48),
             "geo_q": torch.randn(n, 8, generator=g), "geo_hyp_q": torch.randn(n, 16, generator=g), "q_geo": torch.rand(1, 8, generator=g).repeat(n, 1)}
        whole = lean.parked(p)
        assert set(whole) == set(p) and all(torch.equal(whole[k], p[k]) for k in p if k != "n")
        old, new = T.stream_view(T.parked(p), stream, "cpu"), lean.stream_view(whole, stream, "cpu")
        assert set(new) == set(old) and torch.equal(new["freq"], p["freq"])
        rows = torch.randint(0, max({"fea": n_fea, "feq": n_feq, "geo": n}[stream], 1), (40, 6), generator=g)
        for k in T.STREAM_KEYS[stream]:
            assert new[k].shape == old[k].shape and new[k].dtype == old[k].dtype, k
            if len(old[k]):
                assert torch.equal(new[k][rows], old[k][rows]) and torch.equal(new[k][3:20], old[k][3:20]), k
            assert isinstance(new[k], lean.OnCall) == (k not in ("fe_final", "geo_q", "q_fe", "q_geo")), k
        steps = _stream_tensors(new, stream)[2]
        assert steps is None or len(steps) < 2 or steps.stride(0) == 0   # (one row, read by all)
    with pytest.raises(AssertionError, match="differ"):
        lean.one_row(torch.tensor([[1.0, 2.0], [1.0, 3.0]]), "cpu")


def test_fcgs_error_train_moves_row_files_by_several_threads(tmp_path):
    """`loaded` gives what torch.load gives, whatever the blocks its threads read, of a file by torch.save or by `stored`, whose file torch.load
    reads too; `one_ahead` gives the files in their order."""
    import torch

    from gsclab import fcgs_error_train as ET

    g, files = torch.Generator().manual_seed(2), []
    for i in range(3):
        item = {"fea": {"f": {"v": torch.randint(-9, 9, (50 + i, 7, 3), generator=g).to(torch.int16), "y": torch.randn(50 + i, 9, generator=g).half()},
                        "x": torch.randn(50 + i, 5, generator=g), "drawn": 50 + i}}
        files.append(tmp_path / f"{i}.pt")
        torch.save(item, files[-1])
        got = [ET.loaded(files[-1], threads, block) for threads, block in ((1, 100), (4, 100), (4, 4 << 20), (3, 1))]
        for threads, block in ((1, 100), (4, 77), (4, 4 << 20)):
            other = tmp_path / "other.pt"
            other.write_bytes(b"x" * 10 ** 5)                            # (an older, longer file is not left behind it)
            ET.stored(item, other, threads, block)
            assert other.stat().st_size < 10 ** 4
            got += [ET.loaded(other), torch.load(other, weights_only=True)]
        for v in (x["fea"] for x in got):
            assert v["drawn"] == 50 + i and torch.equal(v["x"], item["fea"]["x"])
            assert all(torch.equal(v["f"][k], t) and v["f"][k].dtype == t.dtype for k, t in item["fea"]["f"].items())
    assert [v["fea"]["drawn"] for v in ET.one_ahead(files)] == [50, 51, 52] and list(ET.one_ahead([])) == []
    with pytest.raises(FileNotFoundError):
        ET.loaded(tmp_path / "none.pt")


def test_fcgs_scene_errors_draws_the_rows_of_two_memories_at_once(monkeypatch):
    """The row files of a memory without a head (over the scene's earlier part too), near in the scene and in FCGS's frame, and of E084's M
    from one pass over a made-up scene are those each of them gives alone: rows without candidates (`bare`) and geo's colours included."""
    import types

    import numpy as np
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_dict import SIZES
    from gsclab.fcgs_memory import MemoryHead

    g = torch.Generator().manual_seed(3)
    cum, n, built = [0, 100, 200, 400, 600], 600, []
    steps = {s: torch.ones(SIZES[s][2]) if s == "fea" else torch.rand(SIZES[s][2], generator=g) + 0.5 for s in SE.STREAMS}

    def made() -> dict:
        world = (torch.randn(n, 3, generator=g) * torch.tensor([5.0, 1.0, 0.4]) + 2).double().numpy()
        lower, upper = world.mean(0) - 3 * world.std(0), world.mean(0) + 3 * world.std(0)
        p = {"fe_final": 5 * torch.randn(n, 48, generator=g), "frame": (world, lower, upper), "norm_xyz": torch.from_numpy(SE.SM.to_frame(world, lower, upper)),
             **{k: torch.ones(n, dtype=torch.bool) for k in ("mask_fea", "mask_feq")}, **{k: cum for k in ("kn", "tn", "sn")}, "sites": SE.sites(world)}
        for s in SE.STREAMS:
            C, q = SIZES[s][2], steps[s]
            sym = torch.randint(-5, 5, (n, C), generator=g).float()
            comps = [(sym * q + torch.randn(n, C, generator=g) * q, (torch.rand(n, C, generator=g) + 0.3) * q, torch.randn(n, C, generator=g))
                     for _ in range(3 if s == "geo" else 4)]
            p[s] = {"sym": sym, "comps": comps, "ys": [torch.randn(n, 512, generator=g) for _ in EM.channel_groups(s)]}
        return p

    class Part:
        def __init__(self, model, p, s):
            built.append(s)
            self.model, self.p, self.s, self.col, self.cum, self.dev, self.q = model, p[s], s, EM.Columns(s), cum, "cpu", steps[s]
            self.x_all, self.grids = p[s]["sym"] * self.q, types.SimpleNamespace(xyz=p["norm_xyz"], n=n, cum=cum)

        def rows(self, stage, idx):
            assert all(cum[stage] <= i < cum[stage + 1] for i in idx.tolist())
            return {"x": self.x_all[idx], "q": self.q.expand(len(idx), -1), "idx": idx, "p": self.p}

        def steps(self, r):
            return torch.round(r["x"][:, self.col.live] / self.q[self.col.live])

    def at(r, which):
        return [tuple(t[r["idx"]] for t in c) for c in r["p"]["comps"][which]]

    def add_part(banks, p, world):
        for s in SE.STREAMS:
            banks[s].add(world, p[s]["sym"] * steps[s], steps[s])

    monkeypatch.setattr(SE, "Stream", Part)
    monkeypatch.setattr(SE, "fcgs_components", lambda model, s, r: at(r, slice(0, -1)))
    monkeypatch.setattr(SE, "in_colour_steps", lambda colours, device: colours.half())
    monkeypatch.setattr(SE.T, "base_components", lambda model, extra, s, r: (at(r, slice(None)), [y[r["idx"]] for y in r["p"]["ys"]]))
    monkeypatch.setattr(SE.lean, "stream_view", lambda p, s: p)
    monkeypatch.setattr(SE.SM, "add_part", add_part)
    monkeypatch.setattr(SE.ET, "PIECE", 30)
    parts = [made(), made()]
    frames = [p["frame"] for p in parts]
    extras = {s: (lambda r: at(r, slice(-1, None))[0]) for s in SE.STREAMS}
    heads = {"R": {s: SE.Reach(s, chunk=60, real=True) for s in SE.STREAMS}, "Rn": {s: SE.Reach(s, chunk=60) for s in SE.STREAMS},
             "M": {s: MemoryHead(s, "memory", seed=7) for s in SE.STREAMS}}
    for part in (0, 1):
        def drawn(which):
            built.clear()
            lie = [p["sites"] if k == part or which is not heads["M"] else None for k, p in enumerate(parts[: part + 1])]
            return SE.drawn_rows(None, extras, which, parts, frames, part, 200, torch.Generator().manual_seed(6), True, True, lie)

        both = drawn(heads)
        assert built == [s for s in SE.STREAMS for _ in range(1 + part)]                           # (the earlier part's record, once for R and Rn, and the part)
        assert set(both) == set(heads)
        for name, h in heads.items():
            alone = drawn(h)
            for s in SE.STREAMS:
                a, b = both[name][s], alone[s]
                assert a["f"].keys() == b["f"].keys() and all(torch.equal(v, b["f"][k]) for k, v in a["f"].items()), (part, name, s)
                assert torch.equal(a["x"], b["x"]) and len(a["x"]) == 200 and {k: v for k, v in a.items() if k not in "fx"} == {k: v for k, v in b.items() if k not in "fx"}
        for s in SE.STREAMS:                                            # the same rows and FM's mixture there; M has no candidates in stage 0
            r, m = both["R"][s], both["M"][s]
            assert torch.equal(r["x"], m["x"]) and all(torch.equal(r["f"][k], m["f"][k]) for k in ("m", "ls", "lw", "y"))
            assert m["f"]["bare"].any() and r["f"]["bare"].any() == (part == 0) and ("hue" in r["f"]) == (s == "geo")
            assert torch.equal(r["f"]["lay"], m["f"]["lay"]) and not torch.equal(r["f"]["apart"], m["f"]["apart"])
            assert (r["f"]["apart"][r["f"]["bare"] > 0.5] == 0).all() and r["f"]["apart"].dtype == torch.float16 and r["f"]["apart"].shape == (200, 64, 10)
            assert not torch.equal(r["f"]["v"], both["Rn"][s]["f"]["v"])                          # (other neighbours)


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_scene_errors_stream_bits_of_a_made_up_part(stream, monkeypatch):
    """The whole-scene measurement over a memory without a head, piece by piece as the decoder goes, gives every arm the bits of its
    mixtures over all rows at once; arms that share a reader get the same record; with a share, the arms on it are measured on its files
    only, everyone's bits there beside; the coder's bits follow the ideal ones; the stream's grids are gone when it returns."""
    import gc
    import sys
    import types
    import weakref

    import numpy as np
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_coded_sizes import RUN
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_dict import SIZES
    from gsclab.fcgs_memory import group_bits, group_slices

    def encode(sym, table, run, n, _):                                  # the coder's bytes without its extension: the runs' own entropy
        p = (table[:, 1] - table[:, 0]).double().clamp_min(1e-9)
        return None, torch.ceil(-torch.log2(p).view(-1, run).sum(1) / 8 + 1).long()

    monkeypatch.setitem(sys.modules, "arithmetic", types.SimpleNamespace(arithmetic_encode=encode))
    monkeypatch.setattr(SE.ET, "PIECE", 30)
    g = torch.Generator().manual_seed(8)
    channels, n, cum = SIZES[stream][2], 900, [0, 150, 300, 600, 900]
    q = torch.ones(channels) if stream == "fea" else torch.rand(channels, generator=g) + 0.5
    xyz, sym = torch.rand(n, 3, generator=g), torch.randint(-5, 5, (n, channels), generator=g).float()
    comps = [(sym * q + torch.randn(n, channels, generator=g) * q, (torch.rand(n, channels, generator=g) + 0.3) * q,
              torch.randn(n, channels, generator=g)) for _ in range(3 if stream == "geo" else 4)]
    ys, col = [torch.randn(n, 512, generator=g) for _ in EM.channel_groups(stream)], EM.Columns(stream)

    alive = weakref.WeakSet()

    class Part:
        symbols = staticmethod(lambda: sym * q)

        def __init__(self, *_):
            alive.add(self)
            self.s, self.col, self.cum, self.dev, self.x_all, self.q, self.ql = stream, col, cum, "cpu", type(self).symbols(), q, q[col.live]
            self.grids = types.SimpleNamespace(xyz=xyz, n=n, cum=cum)

        def rows(self, stage, idx):
            assert all(cum[stage] <= i < cum[stage + 1] for i in idx.tolist())
            return {"x": self.x_all[idx], "q": q.expand(len(idx), -1), "idx": idx}

        def steps(self, r):
            return torch.round(r["x"][:, col.live] / q[col.live])

    def base_components(model, extra, s, r):
        return [tuple(t[r["idx"]] for t in c) for c in comps], [y[r["idx"]] for y in ys]

    monkeypatch.setattr(SE, "Stream", Part)
    monkeypatch.setattr(SE.T, "base_components", base_components)

    def reader(form, post, seed, around=False):
        r = CombinedReader(stream, form, True, post, gaps=5, past=True, block=1, alone=True, seed=seed, around=around)
        r.bare = True
        with torch.no_grad():
            for p in r.parameters():
                p.add_(0.03 * torch.randn(p.shape, generator=g))
        return r

    a, b, c = reader("att", True, 1, True), reader("net", False, 2), reader("const", True, 3)
    readers = {k: {stream: r} for k, r in {"a": a, "b": b, "same": a, "c": c}.items()}
    makers = SE.cue_makers(stream, [{"mask_fea": torch.ones(n, dtype=torch.bool), "mask_feq": torch.ones(n, dtype=torch.bool)}], [SE.sites(xyz.numpy())], False, "cpu")
    head, names = SE.Reach(stream, bank=False, chunk=60), ["R", *readers]
    gc.disable()                                                        # (a cycle would keep the grids on the card for the next stream)
    try:
        out, kept = SE.stream_bits(None, None, head, readers, None, stream, names, "R", file_rows=60, makers=makers)
        assert not len(alive)
    finally:
        gc.enable()
    # every arm over all rows at once
    x, rows = torch.round(sym[:, col.live]), np.arange(n)
    pos = SE.positions(head, types.SimpleNamespace(xyz=xyz), cum, None)
    found = pos.near(rows)
    has = found["valid"]
    assert (has == (rows >= 120)).all()                                 # the first file with 64 rows before it
    f, mem = SE.features(stream, col, head, *([tuple(t[has] for t in k) for k in comps], [y[has] for y in ys]), sym * q, q,
                         {k: v[has] for k, v in found.items()}, pos.offsets(rows, found)[has], kept)
    bare = SE.bare_features(col, head, [tuple(t[~has] for t in k) for k in comps], [y[~has] for y in ys], q)
    f.update(SE.told(makers, torch.from_numpy(rows[has]), {k: v[has] for k, v in found.items()}))
    bare.update(SE.told(makers, torch.from_numpy(rows[~has]), None))
    fm = torch.zeros(n, dtype=torch.float64)
    still = torch.zeros(n, dtype=torch.float64)
    for j, cols in enumerate(group_slices(stream)):
        got = group_bits(sym[:, cols] * q[cols], q[cols].expand(n, -1), [tuple(t[:, cols] for t in k) for k in comps], None).double()
        fm += got.sum(1)
        still += got.sum(1) - got[:, col.own[j]].sum(1)
    want = {"FM": fm, "R": fm}
    with torch.no_grad():
        for k, r in (("a", a), ("b", b), ("c", c)):
            v = torch.zeros(n, dtype=torch.float64)
            v[has] = r.bits(EM.unpack(EM.pack(f), "cpu"), x[has]).double().sum(1)
            v[~has] = r.bits(EM.unpack(EM.pack(bare), "cpu"), x[~has]).double().sum(1)
            want[k] = v + still
    want["same"] = want["a"]
    assert out["rows"] == n and set(out["ideal"]) == {"FM", *names} and set(out["coded"]) == set(names)
    for k, v in want.items():
        assert abs(out["ideal"][k] - v.sum().item()) < 1e-4 * v.sum().item(), k
    assert out["coded"]["same"] == out["coded"]["a"]
    for k in names:                                                     # a head per file, a run per 10,000 symbols and block (and at most
        #                                                                 16 bits for a symbol, the ideal bits up to 30)
        assert 0.95 * out["ideal"][k] < out["coded"][k] < 1.02 * out["ideal"][k] + 16 * 4 * (96 + 60 * (channels + 1)), k
    share = SE.Share("scene", 2, 60)
    some, _ = SE.stream_bits(None, None, head, readers, None, stream, names, "R", file_rows=60, makers=makers, share=share, on_share=("b", "c", "same"), part=1)
    taken = torch.tensor([share.takes(1, stream, s, i - cum[s]) for s in range(4) for i in range(cum[s], cum[s + 1])])
    assert 0.2 < taken.float().mean() < 0.8 and all(len(set(taken[i: i + 60].tolist())) == 1 for i in (0, 60, 150, 210, 300, 540, 840))
    assert some["ideal"] == {k: out["ideal"][k] for k in ("FM", "R", "a", "same")} and some["coded"] == {k: out["coded"][k] for k in ("R", "a", "same")}
    there = some["on_share"]
    assert there["rows"] == int(taken.sum()) and set(there["ideal"]) == {"FM", *names} and set(there["coded"]) == set(names)
    for k, v in want.items():
        assert abs(there["ideal"][k] - v[taken].sum().item()) < 1e-4 * v.sum().item(), k
        assert k == "FM" or 0.95 * there["ideal"][k] < there["coded"][k] < out["coded"][k], k
    # nobody asked on every row: the other files are passed over, the same bits on the share
    asked = []
    monkeypatch.setattr(SE.T, "base_components", lambda model, extra, s, r: (asked.append(len(r["idx"])), base_components(model, extra, s, r))[1])
    only, k = SE.stream_bits(None, None, head, readers, None, stream, names, "R", file_rows=60, makers=makers, share=share, on_share=tuple(readers), part=1)
    assert only == {"rows": 0, "ideal": {}, "coded": {}, "on_share": there} and sum(asked) == n        # (the window memory keeps every row)
    assert torch.equal(k.e, kept.e) and torch.equal(k.lk, kept.lk)
    asked.clear()
    few = SE.Reach(stream, bank=False, grow=None, chunk=60)            # (Rp: nothing is kept of the last stage)
    a_few = [SE.stream_bits(None, None, few, readers, None, stream, names, "R", file_rows=60, makers=makers, share=share, on_share=on, part=1)[0]
             for on in (("b", "c", "same"), tuple(readers))]
    assert a_few[1]["on_share"] == a_few[0]["on_share"] and sum(asked) == n + 600 + int(taken[600:].sum())
    monkeypatch.setattr(SE.T, "base_components", base_components)
    assert RUN == 10000
    whole = sym * q                                                     # the symbols on the CPU, their rows on call: the same bits
    monkeypatch.setattr(Part, "symbols", lambda: SE.lean.OnCall(whole, "cpu"), raising=False)
    again, _ = SE.stream_bits(None, None, head, readers, None, stream, names, "R", file_rows=60, makers=makers)
    assert again == out
    # a reader that learns on the rows once they are decoded is shown each piece after its bits were taken, with the features it was asked with
    seen = []
    c.follow = lambda f_, x_, at, rows_: (seen.append((f_, x_, at, rows_)), c.temper.data.add_(0.5) if len(seen) == 2 else None)
    began = []
    c.begin_stream = lambda part, steps: began.append((part, steps, len(seen)))
    later, _ = SE.stream_bits(None, None, head, readers, None, stream, names, "R", file_rows=60, makers=makers, part=3)
    assert len(began) == 1 and began[0][0] == 3 and torch.equal(began[0][1], q[col.live]) and began[0][2] == 0
    assert [(at, r) for *_, at, r in seen] == [(i - cum[s], cum[s + 1] - cum[s]) for s in range(4) for i in range(cum[s], cum[s + 1], 30)]
    assert torch.equal(torch.cat([v[1] for v in seen]), x)
    assert torch.equal(torch.cat([v[0]["v"] for v in seen[4:]]), EM.unpack(EM.pack(f), "cpu")["v"])
    assert {k: v for k, v in later["ideal"].items() if k != "c"} == {k: v for k, v in out["ideal"].items() if k != "c"}
    assert later["ideal"]["c"] != out["ideal"]["c"]                     # (the first two pieces under the old weights, the others under the new ones)


@pytest.mark.parametrize("stream", ["feq", "fea"])
def test_fcgs_scene_errors_mixtures_of_many_blocks_come_in_parts(stream):
    """The measurement gives a reader with many blocks a part of the rows at a time: the answers are those of all rows at once."""
    import torch

    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_passes import Answers, answer

    d = _error_memory_rows(stream, seed=6)
    f, _ = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x = EM.unpack(EM.pack(f), "cpu"), d["x"]
    times = -(-SE.ET.PIECE // len(x))                                   # a whole piece of rows
    f, x = {k: v.repeat(times, *[1] * (v.dim() - 1))[: SE.ET.PIECE - 5] for k, v in f.items()}, x.repeat(times, 1)[: SE.ET.PIECE - 5]
    for block in (1, None):
        r, seen = CombinedReader(stream, "att", True, True, seed=2, block=block, past=True), []
        with torch.no_grad():
            for p in r.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=d["g"]))
            q = d["q"][d["col"].live]
            bits, edges = answer(r, f, x, q)
            assert torch.equal(bits, r.bits(f, x)) and edges.shape == (2, *x.shape) and bool((edges[1] >= edges[0]).all())
            assert torch.allclose(-torch.log2((edges[1] - edges[0]).clamp_min(EM.FLOOR)), bits, atol=2e-2)         # (the symbols' mass, both ways)
            r.register_forward_hook(lambda _, args, out: seen.append(len(args[1])))
            parts = Answers(False)({"a": r, "b": r}, f, x, q)
        rows = {("feq", 1): 512, ("fea", 1): 1024}.get((stream, block), 2048)
        assert sum(seen) == 2 * len(x) and max(seen) == min(rows, len(x)) and all(n == rows for n in seen[:-2]), seen
        for name in ("a", "b"):
            assert torch.allclose(parts[name][0], bits, rtol=1e-4, atol=1e-4) and torch.allclose(parts[name][1], edges, atol=1e-5)


def test_fcgs_combined_points_of_an_arm_on_the_share():
    """What the measurement prints of an arm: its saving on the rows where it was measured, the share's for one that has a head there only."""
    from gsclab import fcgs_combined_train as CT

    every = {"FM": 100.0, "R": 90.0, "full": 80.0, "same": 80.0}
    rec = {s: {"ideal": dict(every), "on_share": {"ideal": {"FM": 10.0, "R": 9.0, "full": 7.0, "same": 7.0, "less": 8.0}}} for s in ("fea", "feq", "geo")}
    del rec["geo"]["ideal"]["same"]                                     # (its geo head is one of its own)
    assert CT.points(rec, "R", "FM") == pytest.approx(10) and CT.points(rec, "full", "R") == pytest.approx(10)
    assert CT.points(rec, "less", "R") == pytest.approx(10) and CT.points(rec, "same", "R") == pytest.approx(20)


def test_fcgs_combined_scenes_take_sets_and_learning_arms(tmp_path, monkeypatch):
    """The sets of scenes by their names, and a checkpoint's arms with and without learning while they are measured: one that learns has a reader
    of its own, beginning at the trained weights, and must be shown every file."""
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab.fcgs_error_memory import STREAMS
    from gsclab.fcgs_head_learning import LearningReader

    sets = {name: CT.plys_of(name) for name in ("dev", "official", "standard", "heldout100f")}
    assert [len(v) for v in sets.values()] == [20, 100, 13, 100] and len({p for v in sets.values() for p in v}) == 233
    assert [p.parents[2].name for p in sets["standard"]][:2] == ["bicycle", "flowers"]
    listed = [line.split("/")[-1] for line in Path("third_party/FCGS/dataset/hash_name_test.txt").read_text().split()]
    assert [CT.scene_id(p) for p in sets["official"]] == listed

    cfg = {"hidden": 16, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "file_rows": 8192, "bare": True, "memory": "R", "seed": 1,
           "constants_lr": 10, "clip": 1.0}
    made = CT.readers_of(["EPADKG.att", "FAKG.att"], "R", 1, cfg)
    with torch.no_grad():
        for per in made.values():
            for r in per.values():
                for w in r.parameters():
                    w.add_(0.01)
    torch.save({"cfg": cfg, "readers": {a: {s: r.state_dict() for s, r in per.items()} for a, per in made.items()}}, tmp_path / "checkpoint.pt")
    load = CT.load_readers
    monkeypatch.setattr(CT, "load_readers", lambda path, arms: load(path, arms, "cpu"))
    seen = []

    def extras_of(c):
        seen.append(c)
        return None, {s: SimpleNamespace(heads_out=None) for s in STREAMS}, None

    learns = "EPADKG.att@head=1e-3+ramp=64"
    arms = ["EPADKG.att", learns, "FAKG.att"]
    out, trained, frozen = CT.asked_readers(str(tmp_path / "checkpoint.pt"), arms, ["EPADKG.att", learns], 4, extras_of)
    assert list(out) == arms and seen == [cfg] and trained == cfg and frozen[0] is None
    for s in STREAMS:
        plain, own = out["EPADKG.att"][s], out[learns][s]
        assert isinstance(own, LearningReader) and not isinstance(plain, LearningReader) and own.learn == {"head": 1e-3, "ramp": 64} and own.file_rows == 8192
        for (k, a), (_, b), (_, c) in zip(plain.named_parameters(), own.reader.named_parameters(), made["EPADKG.att"][s].named_parameters()):
            assert torch.equal(a, b) and torch.equal(a, c) and a is not b and not a.requires_grad, k
    with pytest.raises(AssertionError, match="cannot be measured on a share"):
        CT.asked_readers(str(tmp_path / "checkpoint.pt"), arms, ["EPADKG.att"], 4, extras_of)


def test_fcgs_final_heads_and_ways_of_learning_by_their_names(tmp_path, monkeypatch):
    """gsclab.fcgs_final: in the place of fcgs_combined_train's own, its functions make the refined arms of a checkpoint, with the ways of learning of gsclab.fcgs_replay; `fresh`
    begins at the weights no training has touched; E092's own names give what they gave."""
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_final as FN
    from gsclab import fcgs_passes
    from gsclab import fcgs_third_stage as TS
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_error_memory import STREAMS
    from gsclab.fcgs_head_learning import LearningReader
    from gsclab.fcgs_refined_reader import RefinedReader
    from gsclab.fcgs_replay import ReplayingReader

    for module, name in ((CT, "reader_of"), (CT, "asked_readers"), (CT, "plys_of"), (CT.SE, "parts_of"), (fcgs_passes, "answer")):
        monkeypatch.setattr(module, name, getattr(module, name))        # (put back at the end)
    FN.install()
    assert CT.reader_of is FN.reader_of and CT.asked_readers is FN.asked_readers and fcgs_passes.answer is TS.answer
    monkeypatch.setitem(FN.WANTED, "rows", 0.0)
    monkeypatch.setattr(FN, "SETS", lambda name: [f"{name}{i}" for i in range(10)])
    assert CT.plys_of("set") == [f"set{i}" for i in range(10)] and CT.plys_of("set/4") == ["set0", "set4", "set8"]              # (every n-th scene of a set)
    cfg = {"hidden": 16, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "file_rows": 8192, "bare": True, "memory": "R", "seed": 1,
           "constants_lr": 10, "clip": 1.0}
    made = CT.readers_of(["EPADKG.att", "EPADKG.att+T"], "R", 1, cfg)
    start = {a: {s: {k: v.clone() for k, v in r.state_dict().items()} for s, r in per.items()} for a, per in made.items()}
    with torch.no_grad():
        for per in made.values():
            for r in per.values():
                for w in r.parameters():
                    w.add_(0.01)
    torch.save({"cfg": cfg, "readers": {a: {s: r.state_dict() for s, r in per.items()} for a, per in made.items()}}, tmp_path / "checkpoint.pt")
    load = CT.load_readers
    monkeypatch.setattr(CT, "load_readers", lambda path, arms: load(path, arms, "cpu"))
    out_ = torch.nn.ModuleDict({k: torch.nn.Linear(512, 8) for k in ("mean", "scale", "logit")})
    way = "@head=1e-3+fm=1e-4+ramp=64+replay=3"
    arms = ["EPADKG.att", "EPADKG.att+T", "EPADKG.att+T@head=1e-3+ramp=64", "EPADKG.att+T" + way, "EPADKG.att+T" + way + "+fresh=1"]
    out, trained, _ = CT.asked_readers(str(tmp_path / "checkpoint.pt"), arms, arms, 4, lambda c: (None, {s: SimpleNamespace(heads_out=out_) for s in STREAMS}, None))
    assert list(out) == arms and trained == cfg and FN.WANTED["rows"] == FN.KEPT_ROWS      # (the first scene asks for the main memory of the rows that replay draws from)
    for s in STREAMS:
        plain, third, learns, again, alone = (out[a][s] for a in arms)
        assert type(plain) is CombinedReader and type(third) is RefinedReader and TS.has_third(third) and not TS.has_third(plain)
        assert type(learns) is LearningReader and type(again) is type(alone) is ReplayingReader and all(TS.has_third(r) for r in (learns, again, alone))
        assert (again.replay, again.learn, again.file_rows) == (3, {"head": 1e-3, "fm": 1e-4, "ramp": 64}, 8192) and again.way != alone.way
        for k, v in made["EPADKG.att+T"][s].state_dict().items():
            assert torch.equal(third.state_dict()[k], v) and torch.equal(again.reader.state_dict()[k], v), k
            assert torch.equal(alone.reader.state_dict()[k], start["EPADKG.att+T"][s][k]), k
    own = "EPADKG.att+T@head=3e-3+fm=1e-4+mean=1+replay=1+const=4+geo:head=1e-3+geo:const=0+geo:apart=1+feq:replay=0+feq:mean=0+feq:const=0+feq:fm=0"          # (a stream's own words)
    per = CT.asked_readers(str(tmp_path / "checkpoint.pt"), [own], [own], 4, lambda c: (None, {s: SimpleNamespace(heads_out=out_) for s in STREAMS}, None))[0][own]
    assert type(per["feq"]) is LearningReader and per["feq"].learn == {"head": 3e-3} and per["feq"].fm is None and per["feq"].rates == pytest.approx([3e-2, 3e-3])
    assert type(per["fea"]) is type(per["geo"]) is ReplayingReader and (per["fea"].replay, per["fea"].apart, per["geo"].replay, per["geo"].apart) == (1, False, 1, True)
    assert per["fea"].rates == pytest.approx([1.2e-2, 3e-3, 1e-4]) and per["geo"].rates == pytest.approx([1e-2, 1e-3, 1e-4]) and len(per["geo"].stores) == 2
    with pytest.raises(AssertionError):
        CT.asked_readers(str(tmp_path / "checkpoint.pt"), ["EPADKG.att+T@head=3e-3+mean=1+goe:head=1e-3"] * 1, ["EPADKG.att+T@head=3e-3+mean=1+goe:head=1e-3"], 4,
                         lambda c: (None, {s: SimpleNamespace(heads_out=out_) for s in STREAMS}, None))
    with pytest.raises(AssertionError, match="cannot be measured on a share"):
        CT.asked_readers(str(tmp_path / "checkpoint.pt"), arms, arms[:3], 4, lambda c: (None, {s: SimpleNamespace(heads_out=out_) for s in STREAMS}, None))


def test_main_memory_is_waited_for_before_a_scene_is_read(tmp_path, monkeypatch, capsys):
    """gsclab.main_memory: a job waits until what it asks for and the margin are free, only where the environment names a margin; gsclab.fcgs_final asks before every scene, by its size."""
    import os

    from gsclab import fcgs_final as FN
    from gsclab import main_memory as M

    assert 0 < M.available() < 4096 and M.held(os.getpid(), M.processes()) > 0
    monkeypatch.setattr(M, "CLAIMS", tmp_path / "claims")
    free, naps = iter([3.0, 6.9, 7.0]), []
    monkeypatch.setattr(M, "available", lambda: next(free))
    monkeypatch.setattr(M.time, "sleep", naps.append)
    monkeypatch.delenv("GSCLAB_RAM_MARGIN", raising=False)
    M.wait_for(100, "nobody")                                            # (nothing is asked)
    assert capsys.readouterr().out == "" and not naps and not M.CLAIMS.exists()
    monkeypatch.setenv("GSCLAB_RAM_MARGIN", "5")
    M.wait_for(2, "a scene", every=3)
    said = capsys.readouterr().out
    assert naps == [3, 3] and next(free, None) is None and "a scene waits for 2.0 GB of main memory and 5.0 beside it (3.0 are free)" in said and "goes on after" in said
    assert M.claims()[os.getpid()]["gb"] == 2
    ply = tmp_path / "f00d" / "point_cloud" / "iteration_1" / "point_cloud.ply"
    ply.parent.mkdir(parents=True)
    ply.write_bytes(b"x" * 24800)
    asked = []
    monkeypatch.setitem(FN.WANTED, "rows", 0.0)
    monkeypatch.setattr(M, "wait_for", lambda gb, what: asked.append((gb, what)))
    monkeypatch.setattr(FN, "READ", lambda ply, device: (ply, device, len(asked)))
    assert FN.parts_of(ply, device="cpu") == (ply, "cpu", 1) and asked == [(pytest.approx(FN.PER_MILLION * 1e-4), FN.T.scene_id(ply)[:12])]
    monkeypatch.setitem(FN.WANTED, "rows", 6.3)                          # (what a learner keeps of the decoded rows is asked for once)
    assert FN.parts_of(ply, device="cpu")[2] == 2 and FN.parts_of(ply, device="cpu")[2] == 3
    assert [round(gb, 2) for gb, _ in asked] == [0.0, 6.3, 0.0]


def test_main_memory_counts_off_what_others_have_claimed(tmp_path, monkeypatch, capsys):
    """gsclab.main_memory's claims: a job that was let through takes its part over minutes, and until it has, nobody else counts on it; a claim ends with its process, when its time is over, or when the
    job asks again (what the last one still owes is kept for `grace` seconds by a job that reads ahead)."""
    from gsclab import main_memory as M

    holds, now = {1: 0.1, 10: 2.0, 11: 1.0, 20: 4.0}, {"free": 20.0, "time": 1000.0}
    monkeypatch.setattr(M, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(M, "processes", lambda: {p: ({11: 10}.get(p, 1), 100 + p, gb) for p, gb in holds.items()})      # (10 started 11)
    monkeypatch.setattr(M, "available", lambda: now["free"])
    monkeypatch.setattr(M.time, "time", lambda: now["time"])
    monkeypatch.setenv("GSCLAB_RAM_MARGIN", "5")
    assert M.held(10, M.processes()) == 3.0 and M.free() == 20.0
    M.wait_for(8, "the first", pid=10)
    assert (M.free(), M.free(but=10)) == (12.0, 20.0)
    holds[11], now["free"] = 7.0, 14.0                                  # it has taken 6 of its 8 GB
    assert M.free() == 12.0
    naps = []

    def sleep(seconds):                                                 # (the first one ends while the second waits)
        naps.append(seconds)
        holds.pop(10), holds.pop(11)
        now["free"] = 23.0

    monkeypatch.setattr(M.time, "sleep", sleep)
    M.wait_for(9, "the second", pid=20)
    assert naps == [15.0] and "(12.0 are free)" in capsys.readouterr().out and M.free() == 14.0
    holds[20], now["free"] = 6.0, 21.0                                  # 2 of its 9 GB are taken: 7 are owed
    M.wait_for(5, "its next scene, read ahead", grace=300, pid=20)
    assert M.claims()[20]["gb"] == 12.0 and M.free() == 9.0
    M.wait_for(5, "its next scene", pid=20)
    assert M.claims()[20]["gb"] == 5.0 and M.free() == 16.0
    M.state(20, 16, base=0.0)                                           # a queue's script: up to 16 GB in all, of which 6 are taken
    assert M.free() == 11.0
    M.state(20, 3, until=now["time"] + 10)
    assert M.free() == 18.0
    now["time"] += 11
    assert M.free() == 21.0
    M.state(20, 3)
    monkeypatch.setattr(M, "processes", lambda: {1: (0, 0, 0.1), 20: (1, 999, 1.0)})      # another process with the same number
    assert M.free() == 21.0


def test_main_memory_claims_two_scenes_at_most_and_lets_the_better_rank_go_first(tmp_path, monkeypatch, capsys):
    """gsclab.main_memory: a job that reads ahead claims what this scene and the last one need, however many scenes it has read without taking what it asked for; what a job waits for is left by the jobs
    of a worse rank (GSCLAB_RAM_RANK), not by those of its own rank, and only while it waits and lives."""
    from gsclab import main_memory as M

    holds, now = {1: 0.1, 10: 2.4, 20: 1.0, 30: 1.0}, {"free": 40.0, "time": 1000.0}
    monkeypatch.setattr(M, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(M, "processes", lambda: {p: (1, 100 + p, gb) for p, gb in holds.items()})
    monkeypatch.setattr(M, "available", lambda: now["free"])
    monkeypatch.setattr(M.time, "time", lambda: now["time"])
    monkeypatch.setenv("GSCLAB_RAM_MARGIN", "5")
    monkeypatch.delenv("GSCLAB_RAM_RANK", raising=False)
    for _ in range(5):                                                   # (it never takes what it asks for)
        M.wait_for(3, "a small scene", grace=900, pid=10)
        assert M.claims()[10]["gb"] <= 6.0 and M.free() >= 34.0
    M.drop(10)
    now["free"], waited = 12.0, []

    def meanwhile(seconds):                                             # while the measurement (rank 0) waits for 10 GB, another one of rank 0 and a production of rank 1 ask what is free for them
        waited.append((M.free(rank=0), M.free(rank=1), M.ahead(1, M.processes())))
        now["free"] = 16.0

    monkeypatch.setattr(M.time, "sleep", meanwhile)
    M.wait_for(10, "the measurement", pid=20)
    assert waited == [(12.0, 2.0, 10.0)] and M.ahead(1, M.processes()) == 0 and M.claims()[20]["gb"] == 10
    assert not list(M.CLAIMS.glob("*.waits")) and "goes on after" in capsys.readouterr().out
    M.drop(20)
    monkeypatch.setenv("GSCLAB_RAM_RANK", "1")                           # a production of rank 1 waits: a measurement of rank 0 does not leave anything for it
    waited, now["free"] = [], 7.0
    monkeypatch.setattr(M.time, "sleep", lambda seconds: (waited.append((M.free(rank=0), M.free(rank=2))), now.update(free=8.0)))
    M.wait_for(3, "a production", pid=30)
    assert waited == [(7.0, 4.0)]
    M.write(M.CLAIMS / "20.waits", {"pid": 20, "started": 120, "gb": 5.0, "rank": 0})
    assert M.free(but=30) == 3.0
    holds.pop(20)                                                        # (the waiting job was stopped: its note counts no more)
    assert M.free(but=30) == 8.0


def test_fcgs_rows_wait_by_the_part_that_a_scene_draws(tmp_path, monkeypatch):
    """gsclab.fcgs_rows: fcgs_combined_train's production of row files, asking for the main memory of a scene's parts up to the last one it needs, and reading no more than those."""
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_train as ET
    from gsclab import fcgs_rows as R

    ply = tmp_path / "f00d" / "point_cloud" / "iteration_1" / "point_cloud.ply"
    ply.parent.mkdir(parents=True)
    with ply.open("wb") as f:
        f.truncate(1480 + 248 * 4_350_000)                              # (five parts; no bytes on the disk)
    asked, config = [], tmp_path / "rows.yaml"
    config.write_text("mode: train\nseed: 1\nsplit: train\n")
    for module, name in ((CT, "parts_of"), (CT, "lean"), (ET, "row_files"), (R.SE, "drawn_rows"), (R.SE, "lean"), (R.SE, "bank_view"), (R.SE.SM, "Bank")):
        monkeypatch.setattr(module, name, getattr(module, name))        # (put back at the end)
    monkeypatch.setattr(CT, "main", lambda argv: CT.parts_of(ply, "cpu"))
    monkeypatch.setattr(R, "first_gaussians", lambda ply, rows: (torch.zeros(rows // 1000, 3), torch.zeros(rows // 1000, 56)))
    monkeypatch.setattr(R.main_memory, "wait_for", lambda gb, what, grace=0: asked.append(gb))
    with pytest.raises(AssertionError):
        R.main([str(config)])
    drawn = {seed: ET.draw_of(seed, "f00d", 5)[0] for seed in range(8)}
    assert len(set(drawn.values())) > 1
    for seed, part in drawn.items():
        xyz, fea, count = R.main([str(config), "mode=rows", f"seed={seed}"])
        assert len(xyz) == len(fea) == 1000 * (part + 1) and count == 5 and asked[-1] == R.FIRST + R.FURTHER * part
    R.main([str(config), "mode=rows", "split=dev"])                     # (dev's scenes give all their parts)
    assert asked[-1] == R.FIRST + R.FURTHER * 4
    plys = {}
    for name, n in (("beef", 3_200_000), ("cafe", 900_000), ("d00d", 1_900_000), ("feed", 700_000)):
        plys[name] = tmp_path / name / "point_cloud" / "iteration_1" / "point_cloud.ply"
        plys[name].parent.mkdir(parents=True)
        with plys[name].open("wb") as f:
            f.truncate(1480 + 248 * n)
    monkeypatch.setattr(R, "FILES", lambda cfg, split: [(name, p, None) for name, p in plys.items()])
    assert [name for name, *_ in ET.row_files({}, "dev")] == ["cafe", "feed", "d00d", "beef"]     # (the ones that need the least memory first, else as they are listed)


def test_fcgs_rows_read_a_scene_when_the_last_one_is_done(tmp_path, monkeypatch):
    """The order of reading and working in gsclab.fcgs_rows with make_rows's reading thread: one scene's memory at a time, also for scenes that give all their parts; a scene that fails ends the
    production instead of leaving the thread waiting. What make_rows parks is put away small."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_train as ET
    from gsclab import fcgs_rows as R

    plys = []
    for name, n in (("aaaa", 700_000), ("bbbb", 2_900_000), ("cccc", 1_200_000)):
        plys.append(tmp_path / name / "point_cloud" / "iteration_1" / "point_cloud.ply")
        plys[-1].parent.mkdir(parents=True)
        with plys[-1].open("wb") as f:
            f.truncate(1480 + 248 * n)
    config, told, fails = tmp_path / "rows.yaml", [], []
    config.write_text("mode: rows\nseed: 1\nsplit: dev\n")
    for module, name in ((CT, "parts_of"), (CT, "lean"), (ET, "row_files"), (R.SE, "drawn_rows"), (R.SE, "lean"), (R.SE, "bank_view"), (R.SE.SM, "Bank")):
        monkeypatch.setattr(module, name, getattr(module, name))

    def drawn(model, extras, heads, parts, frames, part):
        told.append(("work", part))
        if part in fails:
            raise ValueError("a scene that fails")

    def production(argv):                                               # (make_rows's order: the next scene is asked for as the work on this one begins)
        reader, ahead = ThreadPoolExecutor(1), None
        for k, ply in enumerate(plys):
            xyz, _, count = (ahead or reader.submit(CT.parts_of, ply, "cpu")).result()
            ahead = reader.submit(CT.parts_of, plys[k + 1], "cpu") if k + 1 < len(plys) else None
            for part in range(count):
                R.SE.drawn_rows(None, {}, {}, [], [], part)
        return "all done"

    monkeypatch.setattr(R, "DRAWN", drawn)
    monkeypatch.setattr(CT, "main", production)
    monkeypatch.setattr(R, "first_gaussians", lambda ply, rows: told.append(("read", rows // 1_000_000)) or (torch.zeros(1, 3), torch.zeros(1, 56)))
    monkeypatch.setattr(R.main_memory, "wait_for", lambda gb, what, grace=0: None)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    assert R.main([str(config)]) == "all done"
    assert told == [("read", 1), ("work", 0), ("read", 3), ("work", 0), ("work", 1), ("work", 2), ("read", 2), ("work", 0), ("work", 1)]
    told.clear()
    fails.append(1)
    with pytest.raises(ValueError, match="a scene that fails"):
        R.main([str(config)])
    assert told == [("read", 1), ("work", 0), ("read", 3), ("work", 0), ("work", 1)]
    monkeypatch.setattr(R.lean, "prepared", lambda model, xyz, fea: {"n": 3, "of": model})
    monkeypatch.setattr(R.lean, "parked", lambda p: p)
    model = SimpleNamespace(Q=1)
    small = CT.lean.parked(CT.lean.prepared(model, None, None))
    assert isinstance(small, R.Compact) and dict(small) == {"n": 3, "of": model} and small.model is model and CT.lean.one_row is R.lean.one_row
    assert R.SE.lean is CT.lean and CT.lean.stream_view is R.stream_view and R.SE.SM.Bank is R.Bank


def test_fcgs_final_makes_the_coordinates_of_a_checkpoint(tmp_path, monkeypatch):
    """mode=coordinates: from a run's training files, for every arm and stream, beside the checkpoint; the arms with `white` learn in them, in the measurement and in the codec's way."""
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_codec
    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_error_train as ET
    from gsclab import fcgs_final as FN
    from gsclab import fcgs_passes
    from gsclab.fcgs_memory import group_slices

    for module, name in ((CT, "reader_of"), (CT, "asked_readers"), (fcgs_passes, "answer")):
        monkeypatch.setattr(module, name, getattr(module, name))
    cfg = {"hidden": 16, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "file_rows": 8192, "memory": "M", "seed": 1, "constants_lr": 10, "clip": 1.0}
    made = CT.readers_of(["EPAD.att"], "M", 1, cfg)
    torch.save({"cfg": cfg, "readers": {a: {s: r.state_dict() for s, r in per.items()} for a, per in made.items()}}, tmp_path / "checkpoint.pt")
    (tmp_path / "rows" / "train").mkdir(parents=True)
    heads, steps = {}, {}
    for i in range(3):
        item = {}
        for s in EM.STREAMS:
            d = _error_memory_rows(s, seed=5 + i)
            f, _ = EM.features(s, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
            item[s] = {"f": EM.pack(f), "x": d["x"].to(torch.int16)}
            steps[s] = d["q"]
        ET.stored(item, tmp_path / "rows" / "train" / f"{i}.pt", 1)
    for s in EM.STREAMS:
        width = max(len(range(*c.indices(10 ** 6))) for c in group_slices(s))
        heads[s] = SimpleNamespace(heads_out=torch.nn.ModuleDict({k: torch.nn.Linear(512, width) for k in ("mean", "scale", "logit")}))
    load = CT.load_readers
    monkeypatch.setattr(CT, "load_readers", lambda path, arms: load(path, arms, "cpu"))
    monkeypatch.setattr(CT, "frozen", lambda memory, seed, c: (None, heads, None))
    monkeypatch.setattr(fcgs_codec, "_steps", lambda model, n, m: (steps["feq"][None], steps["geo"][None]))
    config = tmp_path / "e.yaml"
    config.write_text("mode: coordinates\n")
    assert FN.main([str(config), f"checkpoint={tmp_path}/checkpoint.pt", "arms=EPAD.att", f"rows_dir={tmp_path}/rows", "coordinate_files=2", f"data.model_path={tmp_path}/out"]) == 0
    info = json.loads((tmp_path / "out" / "results.json").read_text())["fcgs"]
    assert info["files"] == ["0.pt", "1.pt", "2.pt"] and set(info["layers"]["EPAD.att"]) == set(EM.STREAMS)
    white = FN.coordinates_of(str(tmp_path / "checkpoint.pt"), "EPAD.att")
    layers = {"reader." + n for n, m in made["EPAD.att"]["geo"].named_modules() if isinstance(m, torch.nn.Linear)} | {"fm.mean", "fm.scale", "fm.logit"}
    assert set(white["geo"]) == layers and all(len(v) == 4 and v[2] is not None and v[0].dtype == torch.float32 for v in white["geo"].values())
    arms = ["EPAD.att@head=1e-3+fm=1e-4+white=1+mean=1+const=4", "EPAD.att@head=1e-3+fm=1e-4+mean=1", "EPAD.att@head=1e-3+fm=1e-4+mean=1+const=4+feq:white=1"]
    monkeypatch.setitem(FN.WANTED, "rows", 1.0)
    out, _, _ = CT.asked_readers(str(tmp_path / "checkpoint.pt"), arms, arms, 4, lambda c: (None, heads, None))
    assert FN.WANTED["rows"] == 0                                        # (no arm draws rows again)
    for s in EM.STREAMS:
        assert ", white " in out[arms[0]][s].way and "white" not in out[arms[1]][s].way and len(out[arms[0]][s].layers) == len(white[s])
        assert out[arms[0]][s].rates == pytest.approx([4e-3, 1e-3, 1e-4]) and out[arms[1]][s].rates == pytest.approx([1e-2, 1e-3, 1e-4])
        assert (", white " in out[arms[2]][s].way) == (s == "feq")
    monkeypatch.undo()


def test_fcgs_combined_rates_read_a_made_up_run(tmp_path, monkeypatch):
    """E094's analysis: a head that takes the same share off every file changes the curve by just that share; the scenes whose pictures do not follow the rates get
    their mean saving; the registered words. Which arm it reads: the addendum's file, as registered while there is none; a judged arm that learns is set beside the still one too."""
    from gsclab.analysis import fcgs_combined_rates as R

    assert R.ways(tmp_path / "none.yaml") == {"judged": "still", "arms": {"still": "EPADKGL.att"}}
    (tmp_path / "ways.yaml").write_text("judged: learning\narms: {still: V.att+AT, learning: 'V.att+AT@head=1e-3+white=1'}\n")
    assert R.ways(tmp_path / "ways.yaml")["arms"]["learning"] == "V.att+AT@head=1e-3+white=1"
    monkeypatch.setattr(R, "HEAD", "judged"), monkeypatch.setattr(R, "STILL", "judged"), monkeypatch.setattr(R.savings, "__defaults__", (R.STREAMS, "coded", "judged", "R"))

    sizes, psnr = [100.0, 80.0, 60.0], [30.0, 29.5, 28.0]
    bd, db, ordered = R.curve_change(sizes, [0.8 * s for s in sizes], psnr)
    assert ordered and bd == pytest.approx(-20) and db > 0
    assert R.curve_change(sizes, [80.0, 60.0, 48.0], [30.0, 30.1, 28.0]) == (pytest.approx(100 * ((0.8 + 0.75 + 0.8) / 3 - 1)), None, False)
    far = R.curve_change(sizes, [0.4 * s for s in sizes], psnr)                                                                      # (no size in common: a rate, no PSNR)
    assert far[0] == pytest.approx(-60) and far[1] is None and far[2]

    def record(rate: int, sid: int, main: float, head: float) -> dict:
        share = {"fea": 0.1, "feq": 0.4, "geo": 0.5}
        return {s: {"rows": 10 + sid, "ideal": {"FM": w * main, "R": w * main, R.HEAD: w * main * (1 - head)}, "coded": {"R": w * main, R.HEAD: w * main * (1 - head)}} for s, w in share.items()}

    rates, gain = {}, {"0.0001": 0.20, "0.0004": 0.185, "0.0016": 0.18}
    for k, r in enumerate(R.RATES):
        main = {f"s{i}": 1000.0 * (3 - k) * (1 + i) for i in range(4)}
        fm = {sid: {s: {"rows": 10 + i, "ideal": v["ideal"]["FM"], "coded": v["coded"]["R"]} for s, v in record(k, i, main[sid], 0).items()} for i, sid in enumerate(main)}
        f0 = {sid: {**{s: {"rows": 10 + i, "ideal": 1.05 * v["ideal"], "coded": 1.05 * v["coded"]} for s, v in fm[sid].items()}, "side": {"xyz": 200.0 * (1 + i), "mask": 50.0 * (1 + i)}} for i, sid in enumerate(main)}
        head = {seed: {sid: record(k, i, main[sid], gain[r] + 0.001 * i + 0.002 * seed) for i, sid in enumerate(main)} for seed in (0, 1)}
        rates[r] = {"F0": f0, "FM": {0: fm, 1: fm}, "head": head}
    pictures = {f"s{i}": {q: {"psnr": p, "ssim": 0.9, "lpips": 0.1} for q, p in (("uncompressed", 29.344), ("0.0001", 29.178), ("0.0004", 29.0), ("0.0016", 28.692))} for i in range(4)}
    text = "\n".join(R.lines(rates, pictures))
    assert "| 1e-4 | +20.250 ± 0.065 (4/4) | +20.150 / +20.350 |" in text and text.count("**成り立つ**") == 3 and "復号しながらの学びの分" not in text
    for rate in rates.values():                                                                                                     # the still head beside a judged one that learns
        for rec in (r for seed in rate["head"].values() for r in seed.values()):
            for s in R.STREAMS:
                rec[s]["coded"]["still"] = 1.25 * rec[s]["coded"][R.HEAD]
    monkeypatch.setattr(R, "STILL", "still")
    more = "\n".join(R.lines(rates, pictures))
    assert more.count("| +20.000 ± 0.000 (4/4) | +20.000 ± 0.000 (4/4) | +20.000 ± 0.000 (4/4) | +20.000 ± 0.000 (4/4) |") == 3 and "復号しながらの学びの分" in more
    assert "| 1e-4 | +1.500 ± 0.000 (4/4)" in text and text.count("**得はレートで変わる**") == 1 and text.count("**ほぼ同じ**") == 1
    assert "超える**（LocoMocoの表1は−10.11%）" in text and "**再現した**" in text and "シーン：0）" in text and "色ごとのPSNR" not in text
    assert "FCGSの論文自身の表（付録の表CとL、小数2桁）との差は：圧縮なし +0.004 dB、FCGS 1e-4 −0.082 dB、FCGS 4e-4 −0.170 dB、FCGS 16e-4 −0.168 dB（記述）。" in text
    by_colour = {sid: {q: {**v, "psnr_channels": v["psnr"] + 0.05} for q, v in p.items()} for sid, p in pictures.items()}
    assert "（FCGSの検証スクリプト）では：圧縮なし +0.050 dB、" in "\n".join(R.lines(rates, by_colour))
    monkeypatch.setattr(R, "files", lambda rate, seed, files=R.files: {**files(rate, seed), "far": {sid: v * (0.3 if sid == "s0" else 0.9) for sid, v in files(rate, seed)["F0"].items()}})
    apart = R.curves(rates, pictures, "far")
    assert (apart["apart"], apart["without_curve"], len(apart["rate"]), len(apart["psnr"])) == (1, 0, 4, 3)
    # beside the registered mean: the scenes that have a curve only, why the others have none, and what the cut of the symbols alone does (the same FM in E094's runs and in E069's)
    assert "BD-rateを出せた4シーンだけでは" in text and text.count("並ばない0、PSNRの幅が0.05 dBに足りない0") == 2 and [R.why(v) for v in ([30.0, 29.0, 28.0], [30.0, 30.1, 28.0], [30.0, 29.98, 29.96])] == ["", "order", "narrow"]
    assert "| 4e-4 | +0.000 ± 0.000 (0/4) | +0.000 ± 0.000 (0/4) | +0.000 ± 0.000 (0/4) | +0.000 ± 0.000 (0/4) |" in text
    odd = {sid: {q: {**v, "psnr": {"s0": {"0.0004": 29.5}, "s1": {"0.0001": 28.72, "0.0004": 28.70}}.get(sid, {}).get(q, v["psnr"])} for q, v in p.items()} for sid, p in pictures.items()}
    some = R.curves(rates, odd, "head")
    assert (some["order"], some["narrow"], some["without_curve"], len(some["defined"]), len(some["rate"])) == (1, 1, 2, 2, 4)
    assert "BD-rateを出せた2シーンだけでは" in "\n".join(R.lines(rates, odd)) and "並ばない1、PSNRの幅が0.05 dBに足りない1" in "\n".join(R.lines(rates, odd))
    cut = {**rates["0.0004"], "FM": {seed: {sid: {s: {**v, "coded": 0.98 * v["coded"]} for s, v in rec.items()} for sid, rec in run.items()} for seed, run in rates["0.0004"]["FM"].items()}}
    assert all(v == pytest.approx(100 * (1 / 0.98 - 1)) for run in R.cut_change(cut).values() for v in run.values())
    whole = R.files(rates["0.0004"], 0)
    assert whole["F0"]["s1"] == pytest.approx(2 * (250 + 2100)) and whole["head"]["s1"] == pytest.approx(2 * (250 + 2000 * (1 - 0.186)))
    assert "まだない" in "\n".join(R.lines({r: {"F0": None, "FM": {}, "head": {}} for r in R.RATES}, None))
    none = {r: {"encode": None, "decode": None} for r in R.RATES}
    assert "まだない" in "\n".join(R.file_lines(rates, none))
    size = {sid: round(whole["head"][sid] * 0.999) // 8 for sid in whole["head"]}                                                   # (bytes; a little less than counted)
    enc = {sid: {"bytes": b, "ledger": {"total": b, "xyz": 9, "geo": b - 9}} for sid, b in size.items()}
    dec = {sid: {"all_equal": True, "fcgs_equal": sid != "s2"} for sid in size}
    row = next(l for l in R.file_lines(rates, {**none, "0.0004": {"encode": enc, "decode": dec}}) if l.startswith("| 4e-4"))
    assert row.endswith("| 4/4 | 3/4 |") and "| 4 | " in row and "| −0.1" in row, row
    rates["0.0016"]["head"][1] = {}
    assert "3つのλと画質がそろってから" in "\n".join(R.lines(rates, pictures))


def test_fcgs_rate_files_keep_and_compare_what_was_written(tmp_path, monkeypatch):
    """gsclab.fcgs_rate_files around a made-up codec: the ledger adds up to the file, the decoder refuses another file, and a symbol that differs in one part shows."""
    from gsclab import fcgs_rate_files as F

    digests = [{"decoder": {"xyz": "a", "geo": "b"}, "fcgs": {"xyz": "a", "geo": "b"}}, {"decoder": {"xyz": "c", "geo": "d"}, "fcgs": {"xyz": "c", "geo": "d"}}]

    def encode_scene(arm, ply, out, max_parts=None, rows=None):
        out.write_bytes(b"x" * 100)
        return {"gaussians": 7, "bytes": 100, "ledger": {"total": 100, "xyz": 40, "geo": 60}, "digests": digests, "seconds": [{"geo": 1.0}] * 2, "peak_gib": 1.0}

    def decode_scene(arm, data):
        got = [dict(d["decoder"]) for d in digests]
        if arm == "wrong":
            got[1]["geo"] = "e"
        return [0] * 7, None, {"bytes": len(data), "digests": got, "seconds": [{"geo": 1.0}] * 2, "decode_seconds": 2.0, "peak_gib": 1.0}

    monkeypatch.setattr(F.Q, "encode_scene", encode_scene)
    monkeypatch.setattr(F.Q, "decode_scene", decode_scene)
    file = tmp_path / "s.bin"
    rec = F.encoded("arm", Path("scene.ply"), file)
    assert file.exists() and not file.with_suffix(".tmp").exists() and rec["bytes"] == 100
    ok, bad = F.decoded("arm", file, rec), F.decoded("wrong", file, rec)
    assert (ok["all_equal"], ok["fcgs_equal"]) == (True, True) and (bad["all_equal"], bad["fcgs_equal"]) == (False, False)
    file.write_bytes(b"y" * 100)
    with pytest.raises(AssertionError, match="not the file"):
        F.decoded("arm", file, rec)


def test_fcgs_rate_files_by_the_rapid_codec(tmp_path, monkeypatch):
    """The same calls around gsclab.fcgs_rapid: a scene is read while the one before it is coded, each once; the ledger names what stands in the lanes' one stream and adds up to the file."""
    import torch

    from gsclab import fcgs_rapid as RA
    from gsclab import fcgs_rate_files as F

    read, digests = [], [{"decoder": {"xyz": "a"}, "fcgs": {"xyz": "a"}}, {"decoder": {"xyz": "b"}, "fcgs": {"xyz": "b"}}]
    monkeypatch.setattr(F.C, "scene_parts", lambda ply: read.append(ply.name) or [(torch.zeros(3, 3), torch.zeros(3, 56)), (torch.zeros(2, 3), torch.zeros(2, 56))])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2 ** 30)
    data = RA.pack("FM", b"12345678", 0.0004, [{k: bytes(20 * i + 7) for i, k in enumerate(RA.SECTIONS)}] * 2)
    monkeypatch.setattr(RA, "encode_scene", lambda arm, parts: (data, {"digests": digests, "seconds": [{"main": 1.0}] * 2, "share": {"mask": 10.2, "geo": 100.7}}))
    monkeypatch.setattr(RA, "decode_scene", lambda arm, got: (torch.zeros(5, 3), torch.zeros(5, 56), {"digests": [d["decoder"] for d in digests], "seconds": [{"main": 1.0}] * 2}))
    plys = [Path("a.ply"), Path("b.ply"), Path("c.ply")]
    codec = F.Rapid(F.Ahead(plys))
    recs = [F.encoded("arm", ply, tmp_path / f"{ply.stem}.bin", codec) for ply in plys]
    assert read == ["a.ply", "b.ply", "c.ply"]
    ledger = recs[1]["ledger"]
    assert recs[1]["gaussians"] == 5 and ledger["total"] == recs[1]["bytes"] == len(data) == sum(v for k, v in ledger.items() if k != "total")
    assert (ledger["mask"], ledger["geo"], ledger["lanes"], ledger["xyz"]) == (10, 101, 2 * 87 - 111, 14)
    got = F.decoded("arm", tmp_path / "b.bin", recs[1], codec)
    assert got["all_equal"] and got["fcgs_equal"] and all(p.exists() for p in RA.SOURCES)


def test_fcgs_carried_learner_goes_on_where_the_last_scene_left_it(tmp_path, monkeypatch):
    """gsclab.fcgs_carried: a learner that begins a scene with what the one before it left (weights, running mean, Adam) and draws again only the scene's own rows is the same as one that is never told
    of a new scene but for the emptied store; a process that goes on from the disk gives the same files as one that was not stopped; the decoder has to have read the same scenes in the same order."""
    import json
    from types import SimpleNamespace

    import pytest
    import torch

    from gsclab import fcgs_carried as CA
    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_replay as RP
    from gsclab.fcgs_memory import group_slices

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "constants_lr": 10.0, "clip": 1.0}
    d = _error_memory_rows("geo", seed=5)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, q = EM.unpack(EM.pack(f), "cpu"), d["x"].float(), d["q"][d["col"].live]
    head = CT.reader_of("VPAD.net", "geo", "M", 0, cfg)
    width = max(len(range(*c.indices(10 ** 6))) for c in group_slices("geo"))
    out = torch.nn.ModuleDict({k: torch.nn.Linear(512, width) for k in ("mean", "scale", "logit")})
    made = {k: v.clone() for k, v in out.state_dict().items()}
    learn = {"head": 3e-3, "fm": 1e-3, "fresh": 1, "mean": 1, "replay": 2}
    make = lambda: RP.ReplayingReader(head, learn, 64, step=32, rows=16, heads_out=out, kept=100)                                      # noqa: E731
    scenes = [slice(0, 150), slice(70, 170), slice(130, 200), slice(20, 110)]
    known = lambda r: [t.clone() for ts in (list(r.state_dict().values()), [t for s in r.opt.state.values() for t in s.values()]) for t in ts]       # noqa: E731

    def through(r, rows) -> float:
        """A scene's bits as the reader codes them, file by file; it learns from every file."""
        n, bits = rows.stop - rows.start, 0.0
        for a in range(0, n, 64):
            k = slice(rows.start + a, rows.start + min(a + 64, n))
            with torch.no_grad():
                bits += float(r.bits({name: v[k] for name, v in f.items()}, x[k]).sum())
            r.follow({name: v[k] for name, v in f.items()}, x[k], a, n)
        return bits

    never, again, r = make(), make(), CA.carried(make())
    for i, rows in enumerate(scenes[:3]):
        if i:
            never.held, never.steps = [], 0
            never.known.clear()
        else:
            never.begin_stream(0, q)
        again.begin_stream(0, q)
        r.begin_stream(0, q)
        want, anew, got = (through(reader, rows) for reader in (never, again, r))
        assert got == want and (got == anew) == (i == 0) and r.taken == never.taken
        assert all(torch.equal(a, b) for a, b in zip(known(r), known(never)))
        r.leave()
    assert all(torch.equal(v, made[k]) for k, v in out.state_dict().items())                                                          # (FM's own networks are nobody's to move)

    # ---------------- the list of scenes: files that a stopped run, and the decoder, give again
    plys = [tmp_path / f"{i}.ply" for i in range(4)]

    def coded(self, name: str, rows) -> str:
        r = self.readers["geo"]
        r.begin_stream(0, q)
        return json.dumps({"arm": name, "bits": through(r, rows)})

    monkeypatch.setattr(CA.F.Rapid, "encode_scene", lambda self, arm, ply, out: out.write_text(coded(self, arm.name, scenes[int(ply.stem)])))
    monkeypatch.setattr(CA.F.Rapid, "decode_scene", lambda self, arm, data: coded(self, arm.name, scenes[json.loads(data)["which"]]))

    def codec(folder: str):
        c = CA.Carrying(tmp_path / folder, plys)
        c.codec = SimpleNamespace(unpack=json.loads)
        c.take({"geo": make()}, "head")
        return c

    whole, arm, files = codec("whole"), SimpleNamespace(name="head"), []
    for ply in plys:
        whole.encode_scene(arm, ply, tmp_path / "file")
        files.append((tmp_path / "file").read_text())
    names = [json.loads(t)["arm"].split("|") for t in files]
    assert [n[:2] for n in names] == [["head", str(i)] for i in range(4)] and len({n[2] for n in names}) == 4
    assert sorted(p.name for p in (tmp_path / "whole").iterdir()) == ["3.pt", "4.pt"]
    codec("whole").encode_scene(arm, plys[3], tmp_path / "file")                                                                      # (stopped after the third scene, or before the fourth's record)
    assert (tmp_path / "file").read_text() == files[3]
    reading = codec("read")
    with pytest.raises(FileNotFoundError):
        reading.decode_scene(arm, json.dumps({**json.loads(files[1]), "which": 1}))
    for i in (0, 1, 2):
        assert reading.decode_scene(arm, json.dumps({**json.loads(files[i]), "which": i})) == files[i]
    other = codec("other")
    other.decode_scene(arm, json.dumps({**json.loads(files[0]), "which": 3}))                                                         # (it learns from other rows)
    with pytest.raises(AssertionError, match="other scenes before"):
        other.decode_scene(arm, json.dumps({**json.loads(files[1]), "which": 1}))
    monkeypatch.setattr(CA, "plys_of", lambda s: [f"{s} {i}" for i in range(3)])
    assert CA.scenes_of("few") == ["few 0", "few 1", "few 2"] and CA.scenes_of("few:back") == ["few 2", "few 1", "few 0"]


def test_fcgs_coded_sizes_give_the_coder_the_same_intervals():
    """The two numbers per symbol that gsclab.fcgs_coded_sizes computes are the ones FCGS's encoder reads from its table (written
    out here as its kernels compute them), they come back exactly through a table of two columns, and symbols of the full
    interval leave the coder's state and bytes as they are."""
    import math

    import torch

    from gsclab.fcgs_coded_sizes import FULL, intervals, spans

    g = torch.Generator().manual_seed(5)
    n, K, chunk = 700, 6, 300
    q = torch.rand(n, generator=g) * 0.3 + 0.01
    v = torch.round(torch.randn(n, generator=g) * 4)
    v[650:] = 2.0                                                       # the last file: more than one level still
    means = (v[:, None] + torch.randn(n, K, generator=g) * 2) * q[:, None]
    scales = torch.exp(torch.randn(n, K, generator=g)) * q[:, None]
    scales[:9, 0] = 0.0
    probs = torch.softmax(torch.randn(n, K, generator=g) * 2, -1)
    x = v * q
    lv, lo, hi = spans(x, q, chunk)
    assert torch.equal(lv, v)
    low, high = intervals(lv, lo, hi, q, means, scales, probs)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        first, last = int(v[a:b].min()), int(v[a:b].max())
        assert (lo[a:b] == first).all() and (hi[a:b] == last).all()
        levels = last - first + 2                                       # the table's columns: the lower edges of first .. last + 1
        edge = ((torch.arange(levels) + first - 0.5).double()[None] * q[a:b].double()[:, None]).float()
        table = None
        for k in range(K):
            cdf = 0.5 * torch.erfc(-(edge - means[a:b, k, None]) / (scales[a:b, k, None].clamp_min(1e-9) * math.sqrt(2.0)))
            table = cdf * probs[a:b, k, None] if table is None else table + cdf * probs[a:b, k, None]
        table = table.clamp(0, 1)
        sym = (v[a:b] - first).long()
        top = float(FULL - (levels - 1))
        rows = torch.arange(b - a)
        c_low = torch.round(table[rows, sym] * top).long() + sym
        c_high = torch.where(sym == levels - 2, FULL, torch.round(table[rows, (sym + 1)] * top).long() + sym + 1)
        assert torch.equal(low[a:b].long(), c_low) and torch.equal(high[a:b].long(), c_high) and (c_high > c_low).all()
    whole = torch.arange(FULL + 1, dtype=torch.float32)                 # every integer survives the two-column table
    assert torch.equal(torch.round(whole / (FULL - 2) * float(FULL - 2)), whole)

    def coded(pairs):
        """encode_arithmetic_kernel on one run: its bytes."""
        lower, upper, pending, bits = 0, 0xFFFFFFFF, 0, []
        for c_low, c_high in pairs:
            span = upper - lower + 1
            upper, lower = (lower - 1 + ((span * c_high) >> 16)) & 0xFFFFFFFF, (lower + ((span * c_low) >> 16)) & 0xFFFFFFFF
            while True:
                if upper < 0x80000000 or lower >= 0x80000000:
                    bit = int(lower >= 0x80000000)
                    bits += [bit] + [1 - bit] * pending
                    pending = 0
                    lower, upper = (lower << 1) & 0xFFFFFFFF, ((upper << 1) & 0xFFFFFFFF) | 1
                elif lower >= 0x40000000 and upper < 0xC0000000:
                    pending += 1
                    lower, upper = (lower << 1) & 0x7FFFFFFF, ((upper << 1) & 0xFFFFFFFF) | 0x80000001
                else:
                    break
        bit = int(lower >= 0x40000000)
        bits += [bit] + [1 - bit] * (pending + 1)
        return bits + [0] * (-len(bits) % 8)

    pairs = list(zip(low[:300].long().tolist(), high[:300].long().tolist()))
    alone = coded(pairs)
    assert alone == coded(pairs + [(0, FULL)] * 700) and len(alone) > 300
    ideal = -torch.log2((high[:300] - low[:300]) / FULL).sum().item()
    assert ideal < len(alone) < ideal + 40


@pytest.mark.skipif("not __import__('torch').cuda.is_available()")
def test_fcgs_coded_sizes_equal_the_coder_s_files(tmp_path):
    """On the GPU: the sizes of encode_mixed_chunks' files, to the bit."""
    import torch

    from gsclab import fcgs_bridge as fb
    from gsclab.fcgs_coded_sizes import Sizes, intervals, spans
    from gsclab.fcgs_dict import encode_mixed_chunks

    fb.fcgs()
    g = torch.Generator(device="cuda").manual_seed(0)
    sizes, want = Sizes(20_000, runs=5), {}
    for name, (n, K, wide) in {"a": (45_001, 21, 3.0), "b": (9_999, 4, 200.0), "c": (20_000, 25, 0.0)}.items():
        q = torch.rand(n, generator=g, device="cuda") * 0.3 + 0.01
        v = torch.round(torch.randn(n, generator=g, device="cuda") * wide)
        means = (v[:, None] + torch.randn(n, K, generator=g, device="cuda") * (wide + 0.2)) * q[:, None]
        scales = torch.exp(torch.randn(n, K, generator=g, device="cuda")) * q[:, None]
        probs = torch.softmax(torch.randn(n, K, generator=g, device="cuda") * 3, -1)
        lists = [[t[:, k].contiguous() for k in range(K)] for t in (means, scales, probs)]
        want[name] = encode_mixed_chunks(v * q, *lists, q, str(tmp_path), name, 20_000)
        sizes.add(name, *intervals(*spans(v * q, q, 20_000), q, means, scales, probs))
    assert sizes.flush() == want


@pytest.mark.parametrize("stream", ["fea", "geo"])
@pytest.mark.parametrize("arm,learn", [("EPAD.net", {"head": 3e-3}), ("EPAD.net", {"numbers": 1e-3, "ramp": 3}), ("EPAD.net", {"head": 1e-3, "fm": 1e-3, "decay": 2}),
                                       ("EPADL.net", {"head": 1e-3, "fm": 1e-3, "ramp": 2})])
def test_fcgs_head_learning_takes_the_steps_of_a_plain_loop(stream, arm, learn):
    """A reader that goes on learning on the decoded files (gsclab.fcgs_head_learning): its answers change once a file is full, by the steps
    a plain loop with Adam takes on it; a scene begins with the trained weights again, its later parts go on; with FM's output
    networks among what learns, the features carry their share of FM's fourth component."""
    import copy

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_head_learning import LearningReader
    from gsclab.fcgs_memory import group_slices

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}}
    d = _error_memory_rows(stream, seed=5)
    f, _ = EM.features(stream, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, q = EM.unpack(EM.pack(f), "cpu"), d["x"].float(), d["q"][d["col"].live]
    head = CT.reader_of(arm, stream, "M", 0, cfg)
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    width = max(len(range(*c.indices(10 ** 6))) for c in group_slices(stream))
    out = torch.nn.ModuleDict({k: torch.nn.Linear(512, width) for k in ("mean", "scale", "logit")})
    file, step, rows, stages = 64, 32, 16, [150, 90]                                               # files of 64, 64, 22 and of 64, 26 rows
    fm = learn.get("fm")
    learning = LearningReader(head, learn, file, step=step, rows=rows, heads_out=out)

    def shifted(f_, new):
        """FM's fourth component as the learnt output networks say it."""
        m, ls, lw = (f_[k].clone() for k in ("m", "ls", "lw"))
        for j, c in enumerate(group_slices(stream)):
            here, own, y = d["col"].here[j], d["col"].own[j], f_["y"][:, j]
            a, b = ({k: net(y)[:, own] for k, net in side.items()} for side in (new, out))
            m[:, here, -1] += (a["mean"] - b["mean"]) / q[here]
            ls[:, here, -1] += torch.log((torch.nn.functional.softplus(a["scale"]) + 1e-6) / (torch.nn.functional.softplus(b["scale"]) + 1e-6))
            lw[:, here, -1] += a["logit"] - b["logit"]
        return {**f_, "m": m, "ls": ls, "lw": torch.log_softmax(lw, -1)}

    def plain_run():
        """The answers after every file by a plain loop."""
        r, nets = copy.deepcopy(head), copy.deepcopy(out)
        base = learn.get("head") or learn.get("numbers")
        sets = [(r.constants(), 10 * base)] + ([(r.network(), base)] if "head" in learn else [])
        every = [[p for ps, _ in sets for p in ps]] + ([list(nets.parameters())] if fm else [])
        sets += [(every[-1], fm)] if fm else []
        opt, n, after = torch.optim.Adam([{"params": ps, "lr": lr} for ps, lr in sets]), 0, []
        ask = (lambda f_: shifted(f_, nets)) if fm else (lambda f_: f_)
        at = 0
        for stage in stages:
            for a in range(0, stage, file):
                for i in range(at + a, at + min(a + file, stage), step):
                    k = slice(i, min(i + step, at + a + file, at + stage))
                    opt.zero_grad()
                    (r.bits(ask({k_: v[k] for k_, v in f.items()}), x[k]).sum() / (k.stop - k.start)).backward()
                    for ps in every:
                        torch.nn.utils.clip_grad_norm_(ps, 1.0)
                    n += 1
                    for group, (_, lr) in zip(opt.param_groups, sets):
                        group["lr"] = lr * min(1, n / learn.get("ramp", 1)) / (1 + (n - 1) / learn.get("decay", 1e30))
                    opt.step()
                with torch.no_grad():
                    after.append(r.bits(ask(f), x))
            at += stage
        return after

    with torch.no_grad():
        first = head.bits(f, x)
    want, runs = plain_run(), []
    for begin in (0, 0, 1):                                             # a scene, another one, and a part that goes on from it
        got, at = [], 0
        learning.begin_stream(begin, q)
        with torch.no_grad():
            before = learning.bits(f, x)
        if begin == 0:
            assert torch.allclose(before, first, atol=2e-4)
        for stage in stages:
            for a in range(0, stage, 32):                               # pieces of 32 rows, two to a file
                k = slice(at + a, at + min(a + 32, stage))
                learning.follow({k_: v[k] for k_, v in f.items()}, x[k], a, stage)
                full = (a + 32) % file == 0 or k.stop == at + stage
                with torch.no_grad():
                    now = learning.bits(f, x)
                assert torch.equal(now, before) != full, (a, stage)
                before = now
                if full:
                    got.append(now)
            at += stage
        runs.append(got)
    assert len(want) == len(runs[0]) == 5
    moved = (want[-1] - first).abs().mean()
    assert moved > 1e-3
    for a, b in zip(runs[0], want):
        assert (a - b).abs().mean() < 0.02 * moved, float((a - b).abs().mean())
    assert all(torch.equal(a, b) for a, b in zip(runs[0], runs[1])) and not torch.equal(runs[2][0], runs[0][0])
    # what the head is asked for is answered as the head does: whole rows, and block by block
    learning.begin_stream(0, q)
    assert learning.updates and learning.blocked == head.blocked and learning.stream == stream and learning.bare == head.bare
    ev = learning.begin(len(x), "cpu")
    with torch.no_grad():
        one, two = (r.group(f, 0) for r in (head, learning))
        for a, b in zip(head.block(one, ev, 0), learning.block(two, ev, 0)):
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)


def test_fcgs_head_learning_starts_adam_from_the_training_rows():
    """The mean squares of the gradients over training rows, and the first step of an Adam that starts from them."""
    import copy

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab.fcgs_head_learning import LearningReader

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}}
    d = _error_memory_rows("geo", seed=6)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x = EM.unpack(EM.pack(f), "cpu"), d["x"].float()
    head = CT.reader_of("EPAD.net", "geo", "M", 0, cfg)
    part = lambda a, b: ({k: v[a: b] for k, v in f.items()}, x[a: b])  # noqa: E731
    learning = LearningReader(head, {"head": 1e-3}, 64, step=32, rows=16)
    learning.begin_stream(0, None)
    squares = learning.mean_squares([part(0, 64), part(64, 140)])       # four steps of 32 rows (the last 12 rows are left out)

    def gradient(r, a):
        r.zero_grad(set_to_none=True)
        fs, xs = part(a, a + 32)
        (r.bits(fs, xs).sum() / 32).backward()
        ps = [*r.constants(), *r.network()]
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        return [p.grad.clone() for p in ps]

    r = copy.deepcopy(head)
    each = [gradient(r, a) for a in (0, 32, 64, 96)]
    want = [sum(g[i] ** 2 for g in each) / 4 for i in range(len(each[0]))]
    assert len(want) == len(squares) and all(torch.allclose(a, b, rtol=2e-2, atol=1e-9) for a, b in zip(squares, want))
    starts = LearningReader(head, {"head": 1e-3}, 32, step=32, rows=16, squares=want)
    starts.begin_stream(0, None)
    starts.follow(*part(200, 232), 0, 32)
    g = gradient(r, 200)
    ps, new, n = [*r.constants(), *r.network()], [*starts.reader.constants(), *starts.reader.network()], len(r.constants())
    for i, (p, now) in enumerate(zip(ps, new)):                         # one step: the mean's correction at step 100,001 is none
        v = 0.999 * want[i] + 0.001 * g[i] ** 2
        move = (1e-2 if i < n else 1e-3) * 0.1 * g[i] / (v.sqrt() + 1e-8)
        assert torch.allclose(p - now, move, atol=2e-5, rtol=5e-2), i


@pytest.mark.parametrize("arm,learn", [("EPAD.net", {"head": 1e-3, "fm": 1e-3, "replay": 2}), ("EPADL.net", {"head": 1e-3, "ramp": 3, "replay": 1, "mean": 1}),
                                       ("EPAD.net", {"head": 2e-3, "mean": 1}), ("EPAD.net", {"head": 3e-3, "replay": 1, "fresh": 1})])
def test_fcgs_replay_takes_more_steps_on_the_decoded_rows(arm, learn):
    """A reader that learns more than once on the decoded rows (gsclab.fcgs_replay): after every step on new rows, steps on rows drawn from the last ones decoded, as a plain
    loop takes them; the rows are coded with the running mean of the weights if it is asked for; `fresh` begins with untrained weights."""
    import copy

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_replay as RP
    from gsclab.fcgs_head_learning import LearningReader, split
    from gsclab.fcgs_memory import group_slices

    assert split("EPADKGL.att@head=1e-3+fm=1e-4+ramp=64+replay=3+mean=1")[1] == {"head": 1e-3, "fm": 1e-4, "ramp": 64, "replay": 3, "mean": 1}
    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "constants_lr": 10.0, "clip": 1.0}
    d = _error_memory_rows("geo", seed=5)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, q = EM.unpack(EM.pack(f), "cpu"), d["x"].float(), d["q"][d["col"].live]
    f = {**f, "bare": torch.zeros(len(x))}
    head, other = (CT.reader_of(arm, "geo", "M", s, cfg) for s in (0, 1))
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in [*head.parameters(), *other.parameters()]:
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    width = max(len(range(*c.indices(10 ** 6))) for c in group_slices("geo"))
    out = torch.nn.ModuleDict({k: torch.nn.Linear(512, width) for k in ("mean", "scale", "logit")})
    extras = {"geo": type("Extra", (), {"heads_out": out})()}
    plain = {k: v for k, v in learn.items() if k not in RP.OWN}
    monkey = RP.learning({"geo": head}, plain, extras, cfg, 1024)["geo"]                          # nothing of its own: fcgs_head_learning's reader
    assert type(monkey) is LearningReader
    assert isinstance(RP.learning({"geo": head}, learn, extras, cfg, 1024, fresh=lambda s: other)["geo"], RP.ReplayingReader)
    file, step, kept, stages = 64, 32, 100, [150, 90]
    start = other if learn.get("fresh") else head
    learning = RP.ReplayingReader(start, learn, file, step=step, rows=16, heads_out=out, kept=kept)
    many, mean = int(learn.get("replay", 0)), bool(learn.get("mean"))

    def plain_run():
        """The weights that code after every file: LearningReader's own steps, one call a step, on the rows a list of the last `kept` ones gives."""
        r, gen, ring, at, n, after = LearningReader(start, plain, step, step=step, rows=16, heads_out=out), torch.Generator().manual_seed(0), [None] * kept, 0, 0, []
        r.begin_stream(0, q)
        slow = {k: v.clone() for k, v in r.state_dict().items()}

        def one(rows):
            nonlocal n
            r.follow({k: v[rows] for k, v in f.items()}, x[rows], 0, len(rows))
            n += 1
            w = 1 - min(0.99, (1 + n) / (10 + n))
            for k, v in r.state_dict().items():
                slow[k].add_(w * (v - slow[k]))

        first = 0
        for stage in stages:
            for a in range(0, stage, file):
                b = min(a + file, stage)
                for i in range(first + a, first + b):
                    ring[at % kept], at = i, at + 1
                for i in range(first + a, first + b, step):
                    one(torch.arange(i, min(i + step, first + b)))
                    for _ in range(many):
                        one(torch.tensor([ring[int(k)] for k in torch.randint(min(at, kept), (step,), generator=gen)]))
                asked = copy.deepcopy(r)
                if mean:
                    asked.load_state_dict(slow)
                with torch.no_grad():
                    after.append(asked.bits(f, x))
            first += stage
        return after

    want = plain_run()
    with torch.no_grad():
        begun = LearningReader(start, plain, file, step=step, rows=16, heads_out=out)
        begun.begin_stream(0, q)
        begun = begun.bits(f, x)
    for scene in range(2):
        got, first = [], 0
        learning.begin_stream(0, q)
        with torch.no_grad():
            assert torch.allclose(learning.bits(f, x), begun, atol=2e-4)
        for stage in stages:
            for a in range(0, stage, 32):
                k = slice(first + a, first + min(a + 32, stage))
                learning.follow({k_: v[k] for k_, v in f.items()}, x[k], a, stage)
                if (a + 32) % file == 0 or k.stop == first + stage:
                    with torch.no_grad():
                        got.append(learning.bits(f, x))
            first += stage
        assert len(got) == len(want) == 5 and learning.steps == (1 + many) * 8
        moved = (want[-1] - begun).abs().mean()
        assert moved > 1e-3
        for a, b in zip(got, want):
            assert (a - b).abs().mean() < 0.02 * moved, float((a - b).abs().mean() / moved)
    # two learners that share the decoded rows take the steps they take alone
    if many:
        store = RP.Decoded(kept)
        ways = (learn, {**learn, "replay": many + 1})
        make = lambda way, **kw: RP.ReplayingReader(start, way, file, step=step, rows=16, heads_out=out, **kw)  # noqa: E731
        together, alone = [make(way, known=[RP.Shared(store)]) for way in ways], [make(way, kept=kept) for way in ways]
        for scene in range(2):
            for r in (*together, *alone):
                r.begin_stream(0, q)
            first = 0
            for stage in stages:
                for a in range(0, stage, file):
                    k = slice(first + a, first + min(a + file, stage))
                    for r in (*together, *alone):
                        r.follow({k_: v[k] for k_, v in f.items()}, x[k], a, stage)
                first += stage
            assert store.n == kept
            for a, b in zip(together, alone):
                assert all(torch.equal(u, v) for u, v in zip(a.state_dict().values(), b.state_dict().values())), scene
    # a file that comes whole is learnt as one that comes in pieces, to the bit
    ends = []
    for size in (file, 32):
        r, first = RP.ReplayingReader(start, learn, file, step=step, rows=16, heads_out=out, kept=kept), 0
        r.begin_stream(0, q)
        for stage in stages:
            for a in range(0, stage, size):
                k = slice(first + a, first + min(a + size, stage))
                r.follow({k_: v[k] for k_, v in f.items() if k_ != "bare"}, x[k], a, stage)
            first += stage
        ends.append((r.steps, *r.state_dict().values()))
    assert ends[0][0] == ends[1][0] == (1 + many) * 8 and all(torch.equal(u, v) for u, v in zip(ends[0][1:], ends[1][1:]))
    # the codec's way of asking goes by the same weights as the bits
    ev = learning.begin(len(x), "cpu")
    slow = copy.deepcopy(learning.reader)
    with torch.no_grad():
        for a, b in zip(slow.block(slow.group(learning.corrected(f), 0), ev, 0), learning.block(learning.group(f, 0), ev, 0)):
            assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("arm,learn,rows", [("EPADL.net", {"head": 1e-3, "ramp": 3, "mean": 1}, 8), ("EPADL.net", {"head": 1e-3, "ramp": 3, "mean": 1}, 32),
                                            ("EPAD.net", {"head": 1e-3, "fm": 1e-3, "replay": 1, "apart": 1, "mean": 1}, 8)])
def test_fcgs_replay_captured_step_is_one_graph(arm, learn, rows, monkeypatch):
    """gsclab.fcgs_replay on the card: a step and its passes are one graph, which reads the step's rows at once, and two such graphs take turns. The bits and the weights are those of the
    steps as they are taken without graphs, also for a file whose last step is short of a pass or of rows in one, and with a step's rows in one pass."""
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_head_learning as HL
    from gsclab import fcgs_replay as RP
    from gsclab.fcgs_memory import group_slices

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "constants_lr": 10.0, "clip": 1.0}
    d = _error_memory_rows("geo", seed=5)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, q = EM.unpack(EM.pack(f), "cpu"), d["x"].float(), d["q"][d["col"].live]
    head = CT.reader_of(arm, "geo", "M", 0, cfg)
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    width = max(len(range(*c.indices(10 ** 6))) for c in group_slices("geo"))
    out = torch.nn.ModuleDict({k: torch.nn.Linear(512, width) for k in ("mean", "scale", "logit")})
    file, step, stages = 64, 32, [64 + 32 + 3, 64 + 14, 40]                                 # (steps of 32, 3, 14 and 8 rows: 4, 1, 2 and 1 passes of 8)
    launched = []

    def captured(work, pool):
        """What a captured graph does: nothing at its capture, the same work at every launch."""
        name = f"{work.__name__} {len({n for n in launched})}"
        return SimpleNamespace(replay=lambda: (launched.append(name), work()))

    monkeypatch.setattr(HL, "captured", captured)
    ends = []
    for graphs in (False, True):
        r = RP.ReplayingReader(head, learn, file, step=step, rows=rows, heads_out=out, kept=100)
        r.kept = graphs                                                                     # (on the CPU it says no)
        for scene in range(2):
            r.begin_stream(0, q)
            first, asked = 0, []
            for stage in stages:
                for a in range(0, stage, 32):
                    k = slice(first + a, first + min(a + 32, stage))
                    with torch.no_grad():
                        asked.append(r.bits({k_: v[k] for k_, v in f.items()}, x[k]))
                    r.follow({k_: v[k] for k_, v in f.items()}, x[k], a, stage)
                first += stage
            ends.append((r.steps, torch.cat(asked), [v.clone() for v in r.state_dict().values()]))
        if graphs:
            assert set(r.graphs) == {"whole 0", "whole 1"} and set(launched) == {"_whole 0", "_whole 1"} and len(launched) == 2 * 9 * (1 + int(learn.get("replay", 0)))
            assert r.whole["_x"].shape[0] == step and r.whole["_counted"].sum() in (step, 3, 14, 8)
        else:
            assert not launched and not r.graphs and not r.whole
    assert all(e[0] == ends[0][0] for e in ends) and float((ends[0][1] - ends[0][1][:1]).abs().max()) > 0
    for e in ends[1:]:
        assert torch.equal(e[1], ends[0][1]) and all(torch.equal(u, v) for u, v in zip(e[2], ends[0][2]))


def test_fcgs_replay_thins_its_steps_as_the_scene_grows():
    """gsclab.fcgs_replay's `thin`: every new row is learnt up to the first n, then as many steps follow for every e-fold of the rows as those took, on the first rows of a file that is due:
    the weights of a learner that has seen those rows only; with `apart` the first stage and the later ones count apart; `replay` still adds its steps to each; a scene begins anew."""
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_replay as RP
    from gsclab.fcgs_head_learning import LearningReader

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "constants_lr": 10.0, "clip": 1.0}
    d = _error_memory_rows("geo", seed=5)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, q = EM.unpack(EM.pack(f), "cpu"), d["x"].float(), d["q"][d["col"].live]
    f = {**f, "bare": torch.zeros(len(x))}
    pick = torch.arange(256) % len(x)
    f, x = {k: v[pick] for k, v in f.items()}, x[pick]
    head = CT.reader_of("EPAD.net", "geo", "M", 0, cfg)
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    file, step = 64, 32
    for more, want in (({}, [2, 4, 5, 5]), ({"apart": 1}, [2, 4, 2, 4]), ({"replay": 1}, [4, 8, 10, 10])):      # 2 (1 + ln 2) = 3.4, 2 (1 + ln 3) = 4.2, 2 (1 + ln 4) = 4.8 steps are due
        r = RP.ReplayingReader(head, {"head": 1e-3, "thin": 64, **more}, file, step=step, rows=16, kept=100)
        assert "thin 64" in r.way
        ends = []
        for scene in range(2):
            r.begin_stream(0, q)
            steps = []
            for stage in range(2):
                for a in (0, 64):
                    k = slice(128 * stage + a, 128 * stage + a + 64)
                    before = r.steps
                    r.follow({k_: v[k] for k_, v in f.items()}, x[k], a, 128)
                    steps.append(r.steps if not (more.get("apart") and stage == 0 and a == 64) else before + 2)  # (the turn to the later stages' learner comes with the stage's last file)
            assert steps == want, (more, steps)
            ends.append({k: v.clone() for k, v in r.state_dict().items()})
        assert all(torch.equal(ends[0][k], ends[1][k]) for k in ends[0])
        if more.get("replay"):
            continue
        plain = LearningReader(head, {"head": 1e-3}, step, step=step, rows=16)
        plain.begin_stream(0, q)
        for at in ((128, 160, 192, 224) if more else (0, 32, 64, 96, 128)):                             # (`apart`: the learner that is there at the end has seen the second stage only)
            plain.follow({k: v[at: at + step] for k, v in f.items()}, x[at: at + step], 0, step)
        assert all(torch.equal(ends[0][k], v) for k, v in plain.state_dict().items())


def _late_case(stream, letters, seed=3, own=True):
    """A made-up trained head with every cue (`own`: FM's errors at the candidates too) and rows for it: (reader, features, symbols, FM's output networks, the channels' steps, generator)."""
    import torch

    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_error_memory import LIVE
    from gsclab.fcgs_memory import group_slices
    from gsclab.fcgs_refined_reader import RefinedReader

    f, x, g = _combined_rows(stream, seed=seed)
    n, x = 192, x[:192].float()
    f = {k: v[:n] for k, v in f.items()}
    f.update(lay=torch.randn(n, 24, generator=g), apart=torch.cat([torch.randn(n, 64, 6, generator=g), torch.rand(n, 64, 4, generator=g)], -1), bare=torch.zeros(n))
    if stream == "geo":
        f.update(like=36 * torch.rand(n, 64, 4, generator=g) ** 3, hue=torch.randn(n, 48, generator=g).clamp(-3, 3))
    kw = dict(seed=2, past=True, block=1, alone=True, colour=stream == "geo", around=True, local=True, hidden=32)
    r = RefinedReader(stream, "att", own, True, letters, **kw) if letters else CombinedReader(stream, "att", own, True, **kw)
    out = torch.nn.ModuleDict({k: torch.nn.Linear(512, max(len(range(*c.indices(10 ** 6))) for c in group_slices(stream))) for k in ("mean", "scale", "logit")})
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.03 * torch.randn(p.shape, generator=g))
    r.bare = True
    return r.requires_grad_(False), f, x, out, 0.01 * torch.arange(1.0, len(LIVE[stream]) + 1), g


@pytest.mark.parametrize("stream,letters", [("fea", ""), ("feq", "T"), ("geo", "AJT")])
def test_fcgs_late_head_teaches_the_last_stage_only(stream, letters):
    """gsclab.fcgs_late_head: at first the trained head's mixtures; the slopes of what learns are the bits' (against differences), all else has none; while it learns (with the running mean,
    stages apart, white coordinates) the early part and the head's own upstream numbers stay as they were; asked block by block it gives the whole rows' mixtures after the steps too."""
    import copy

    import torch

    from gsclab import fcgs_block_reader as B
    from gsclab import fcgs_replay as RP
    from gsclab import fcgs_third_stage as TS
    from gsclab.fcgs_head_learning import LearningReader
    from gsclab.fcgs_late_head import LATE, LateHead

    head, f, x, out, q, g = _late_case(stream, letters)
    late = LateHead(head)
    first = [n.split(".")[0] for n, _ in head.named_parameters()]
    upstream = {"rep", "query", "key", "beta", "temper", "relations", "lin_like", "lin_apart", "lin_move", "judge"}
    assert set(first) - LATE <= upstream and upstream & LATE == set()   # every number of the head is on one of the two sides
    taught = [*late.constants(), *late.network()]
    assert {id(p) for p in taught} == {id(p) for n, p in head.named_parameters() if n.split(".")[0] in LATE} and len({id(p) for p in taught}) == len(taught)
    with torch.no_grad():
        for a, b in zip(late(f, x), head(f, x)):
            assert torch.allclose(a, b, atol=1e-6)
        assert torch.allclose(late.bits(f, x), head.bits(f, x), atol=1e-5)
    # the slopes, against differences in double precision
    f64, x64 = {k: v.double() if v.is_floating_point() else v for k, v in f.items()}, x.double()
    wide = LateHead(copy.deepcopy(head).double())
    for r in (wide.early, wide.late):                                   # (the tables of the order are no parameters)
        for o in (r.by_group, r.by_block, r.col, r):
            for k, v in list(vars(o).items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    setattr(o, k, v.double())
        r.turns = {k: v.double() for k, v in r.turns.items()}
    mine = [*wide.constants(), *wide.network()]
    for p in mine:
        p.requires_grad_(True)
    rows = slice(0, 24)
    part, there = {k: v[rows] for k, v in f64.items()}, x64[rows]
    wide.bits(part, there).sum().backward()
    assert all(p.grad is None for p in wide.early.parameters()) and all(p.requires_grad or p.grad is None for p in wide.late.parameters())
    way = [torch.randn(p.shape, generator=g, dtype=torch.double) for p in mine]
    slope = sum(float((p.grad * d).sum()) for p, d in zip(mine, way) if p.grad is not None)
    ends = []
    for sign in (1, -1):
        with torch.no_grad():
            for p, d in zip(mine, way):
                p.add_(sign * 1e-6 * d)
            ends.append(float(wide.bits(part, there).sum()))
            for p, d in zip(mine, way):
                p.sub_(sign * 1e-6 * d)
    assert abs((ends[0] - ends[1]) / 2e-6 - slope) < 1e-3 * abs(slope) + 1e-3, (ends, slope)
    # the learner
    learn = {"head": 3e-3, "fm": 1e-3, "ramp": 2, "last": 1}
    make = lambda way, **kw: RP.ReplayingReader(head, way, 64, step=32, rows=16, heads_out=out, kept=100, **kw)  # noqa: E731
    whole = make({k: v for k, v in learn.items() if k != "last"})
    whole.begin_stream(0, q)
    white = RP.coordinates(RP.moments_of(whole, iter([({k: v[:96] for k, v in f.items()}, x[:96])]), slopes=False, rows=32), 0.03)
    ways = (make(learn), make({**learn, "mean": 1, "apart": 1, "white": 1, "thin": 64}, white=white))
    assert all("last stage only" in r.way for r in ways) and "last stage only" not in whole.way
    with pytest.raises(AssertionError):
        make({**learn, "fresh": 1})
    for r in ways:
        for scene in range(2):
            r.begin_stream(0, q)
            with torch.no_grad():
                begun = r.bits(f, x)
                assert torch.allclose(begun, head.bits(f, x), atol=2e-3)
            for at in range(0, 192, 64):
                r.follow({k: v[at: at + 64] for k, v in f.items()}, x[at: at + 64], at % 128, 128 if at < 128 else 64)
        start = dict(head.named_parameters())
        for taught in {r.taught()[0], r.reader}:
            assert all(torch.equal(p, start[n]) for n, p in taught.early.named_parameters())
            moved = {n for n, p in taught.late.named_parameters() if not torch.equal(p, start[n])}
            assert moved and {n.split(".")[0] for n in moved} <= LATE and {"net.4.weight", "lin", "bias", "lin_past"} <= moved, moved
        with torch.no_grad():
            after = r.bits(f, x)
            assert (after - begun).abs().mean() > 1e-3
            mixtures = r(f, x)
        # block by block, as the quick codec asks
        asked = B.blockwise(r)
        with torch.no_grad():
            asked.hold(len(x), x.device)
            ev = asked.begin(len(x), x.device)
            asked.gather(f, ev)
            if letters:
                shift = TS.inner(r).moved(TS.middle(*TS.edges_of(x, *mixtures))) if "T" in letters else None
            for j in range(len(head.col.here)):
                now = asked.group(f, j)
                for k in [k for k, u in enumerate(head.by_block.group.tolist()) if u == j]:
                    c = head.by_block.here[k].start
                    assert all(torch.allclose(m[:, 0], w[:, c], rtol=3e-3, atol=3e-3) for m, w in zip(asked.block(now, ev, k), mixtures)), (j, k)
                    asked.decoded(now, ev, k, x[:, c: c + 1])
            if "T" in letters:
                r_ = TS.middle(*TS.edges_of(x, *mixtures))
                assert all(torch.allclose(a, b[:, 3], atol=1e-4) for a, b in zip(TS.moved_one(TS.inner(r), r_, 3), shift))
    assert isinstance(ways[0], LearningReader)


@pytest.mark.parametrize("learn", [{"head": 2e-3, "fm": 1e-3, "replay": 1, "mean": 1, "ramp": 3}, {"head": 2e-3}])
def test_fcgs_replay_first_stage_apart(learn):
    """With `apart` the first stage of every part and the later stages have learners of their own: each codes and learns as one that sees no other rows, over the parts of a scene,
    and a new scene begins anew; without it one learner goes through all of them."""
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_replay as RP
    from gsclab.fcgs_memory import group_slices

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}}
    d = _error_memory_rows("geo", seed=5)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, q = EM.unpack(EM.pack(f), "cpu"), d["x"].float(), d["q"][d["col"].live]
    f = {**f, "bare": torch.zeros(len(x))}
    head = CT.reader_of("EPAD.net", "geo", "M", 0, cfg)
    out = torch.nn.ModuleDict({k: torch.nn.Linear(512, max(len(range(*c.indices(10 ** 6))) for c in group_slices("geo"))) for k in ("mean", "scale", "logit")})
    make = lambda way: RP.ReplayingReader(head, way, 64, step=32, rows=16, heads_out=out, kept=100)  # noqa: E731
    both, one = make({**learn, "apart": 1}), make(learn)
    first, later = make(learn), make(learn)
    assert "apart True" in both.way and "apart False" in one.way and both.way != one.way
    parts = [[40, 30, 34], [36, 60]]                                     # the rows of the stages, a part after the other
    for scene in range(2):
        at = 0
        for r in (first, later):
            r.begin_stream(0, q)
        for part, stages in enumerate(parts):
            for r in (both, one):
                r.begin_stream(part, q)
            for g, stage in enumerate(stages):
                own = later if g else first
                rows = slice(at, at + stage)
                with torch.no_grad():                                   # before the stage's first row is learnt
                    assert torch.equal(both.bits(f, x), own.bits(f, x)), (scene, part, g)
                    if g or part:
                        assert not torch.equal(both.bits(f, x), one.bits(f, x))
                for a in range(0, stage, 32):
                    k = slice(rows.start + a, min(rows.start + a + 32, rows.stop))
                    for r in (both, one, own):
                        r.follow({k_: v[k] for k_, v in f.items()}, x[k], a, stage)
                assert (both.steps, both.taken) == ((own.steps, own.taken) if g else (0, 0) if not part else (later.steps, later.taken))
                at += stage


@pytest.mark.parametrize("both", [False, True])
def test_fcgs_replay_learns_in_white_coordinates(both):
    """`white`: the linear layers' numbers move in the coordinates of the training rows' second moments, as those of a head whose layers are written U W T do; in the plain coordinates
    nothing changes; a scene starts from the trained weights again, also with two learners and the running mean."""
    import copy

    import torch
    from torch import nn

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_replay as RP
    from gsclab.fcgs_head_learning import LearningReader
    from gsclab.fcgs_memory import group_slices

    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}}
    d = _error_memory_rows("geo", seed=5)
    f, _ = EM.features("geo", d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
    f, x, q = EM.unpack(EM.pack(f), "cpu"), d["x"].float(), d["q"][d["col"].live]
    f = {**f, "bare": torch.zeros(len(x))}
    head = CT.reader_of("EPAD.att", "geo", "M", 0, cfg)
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    out = nn.ModuleDict({k: nn.Linear(512, max(len(range(*c.indices(10 ** 6))) for c in group_slices("geo"))) for k in ("mean", "scale", "logit")})
    learn = {"head": 6e-4 if both else 3e-3, "fm": 2e-4 if both else 1e-3, "ramp": 2}         # (with both sides white a rate moves the head much further)
    make = lambda way, **kw: RP.ReplayingReader(head, way, 64, step=32, rows=16, heads_out=out, kept=100, **kw)  # noqa: E731
    plain = make(learn)
    plain.begin_stream(0, q)
    part = lambda a, b: ({k: v[a: b] for k, v in f.items()}, x[a: b])  # noqa: E731
    moments = RP.moments_of(plain, iter([part(0, 60), part(60, 200)]), slopes=both, rows=20)
    layers = {"reader." + n: m for n, m in RP.linears(head)} | {"fm." + n: m for n, m in RP.linears(out)}
    assert set(moments) == set(layers)
    M = moments["fm.mean"][0]                                           # FM's output networks see the features of the four channel groups
    y = f["y"][:200].reshape(-1, 512).double()
    want = torch.cat([y, torch.ones(len(y), 1, dtype=torch.double)], 1)
    assert torch.allclose(M, want.T @ want / len(want), rtol=1e-5)
    white = RP.coordinates(moments, 0.03)
    for n, (T, back, U, undo) in white.items():
        a, slope = moments[n]
        assert torch.allclose(T, T.T, atol=1e-5 * float(T.abs().max())) and torch.allclose(T.double() @ back.double(), torch.eye(len(T), dtype=torch.double), atol=2e-3)
        assert torch.allclose((T.double() @ a @ T.double()).trace(), a.trace(), rtol=1e-3) and (U is None) == (not both) == (slope is None)
        spread = lambda A: float(A.diagonal().max() / A.diagonal().mean())  # noqa: E731
        assert spread(torch.linalg.eigvalsh(T.double() @ a @ T.double()).diag()) < 1.001 * spread(torch.linalg.eigvalsh(a).diag())

    class Written(nn.Module):                                           # the layer as U W T, its W taught by the plain learner
        def __init__(self, of, T, back, U, undo):
            super().__init__()
            self.in_features, self.bias, self.T, self.U = of.in_features, None, T, torch.eye(of.out_features) if U is None else U
            W = torch.cat([of.weight, of.bias[:, None]], 1) if of.bias is not None else of.weight
            self.W = nn.Parameter(((torch.eye(len(W)) if undo is None else undo) @ W @ back).detach().clone())

        def forward(self, z):
            w = self.U @ self.W @ self.T
            return nn.functional.linear(z, w[:, : self.in_features], w[:, self.in_features] if w.shape[1] > self.in_features else None)

    def written(module, prefix):
        module = copy.deepcopy(module)
        for n, m in RP.linears(module):
            parent, last = module.get_submodule(n.rpartition(".")[0]) if "." in n else module, n.rpartition(".")[2]
            new = Written(m, *white[prefix + n])
            if isinstance(parent, nn.Sequential):
                parent[int(last)] = new
            elif isinstance(parent, nn.ModuleDict):
                parent[last] = new
            else:
                setattr(parent, last, new)
        return module

    other = LearningReader(written(head, "reader."), learn, 64, step=32, rows=16, heads_out=written(out, "fm."))
    same = make({**learn, "white": 1}, white=white)
    nothing = make({**learn, "white": 1}, white={n: (torch.eye(len(T)), torch.eye(len(T)), None, None) for n, (T, *_) in white.items()})
    assert len({r.way for r in (plain, same, nothing)}) == 3 and "white" in same.way and "white" not in plain.way
    with pytest.raises(AssertionError):
        make({**learn, "white": 1})
    for scene in range(2):
        for r in (plain, other, same, nothing):
            r.begin_stream(0, q)
        with torch.no_grad():
            still = plain.bits(f, x)
            assert torch.allclose(same.bits(f, x), still, atol=1e-6)
        for a in range(0, 192, 64):
            for r in (plain, other, same, nothing):
                r.follow(*part(a, a + 64), a, 192)
            with torch.no_grad():
                got = {k: r.bits(f, x) for k, r in (("plain", plain), ("other", other), ("same", same), ("nothing", nothing))}
            assert torch.allclose(got["nothing"], got["plain"], atol=2e-3, rtol=1e-3)
            gap = lambda k, j: float((got[k] - (still if j is None else got[j])).abs().max())  # noqa: E731
            assert gap("same", "other") < 0.05 * min(gap("same", "plain"), gap("same", None)), (scene, a, gap("same", "other"), gap("same", "plain"), gap("same", None))
    # with everything else that a learner may do
    full = make({**learn, "white": 1, "replay": 1, "mean": 1, "apart": 1}, white=white)
    runs = []
    for scene in range(2):
        for p, stages in enumerate([[64, 64], [64, 40]]):
            full.begin_stream(p, q)
            at = 128 * p
            for stage in stages:
                full.follow(*part(at, at + stage), 0, stage)
                at += stage
                with torch.no_grad():
                    runs.append(full.bits(f, x))
    assert all(torch.equal(a, b) for a, b in zip(runs[:4], runs[4:]))
    assert torch.equal(runs[0], still) and torch.equal(runs[1], runs[2]) and len({float(r.sum()) for r in runs}) == 3       # (the later stages' learner waits while the first stage's learns)


# ---------------------------------------------------------------- the quick codec

@pytest.mark.parametrize("lanes", [8, 256])
def test_fcgs_lanes_decode_what_they_encode(lanes):
    """gsclab.fcgs_lanes: blocks of any length under tables of Gaussian mixtures come back; every level of a table keeps a share of at least 2^-16,
    the shares are the mixtures' to that precision, and the file holds the symbols' bits, the lanes' last states and nothing else."""
    import torch

    from gsclab import fcgs_lanes as L

    g = torch.Generator().manual_seed(1)
    enc, blocks, bits, ideal = L.Encoder(lanes), [], 0.0, 0.0
    for k in range(24):
        n, levels = int(torch.randint(1, 900, (), generator=g)), int(torch.randint(2, 200, (), generator=g))
        size, lo = 2 ** (levels - 1).bit_length(), int(torch.randint(-300, 300, (), generator=g))
        mean, wide = lo + levels * (0.5 + 0.2 * torch.randn(n, 1, generator=g)), 0.05 + levels / 8 * torch.rand(n, 1, generator=g)
        means, scales = mean + wide * torch.randn(n, 3, generator=g), wide * torch.exp(0.3 * torch.randn(n, 3, generator=g))
        probs = torch.softmax(torch.randn(n, 3, generator=g), -1)
        t = L.table(means, scales, probs, torch.tensor(lo), torch.tensor(levels), size)
        assert t.shape == (n, size + 1) and (t[:, 0] == 0).all() and (t[:, levels:] == 2 ** L.BITS).all() and (t[:, : levels + 1].diff(dim=1) >= 1).all()
        edges = lo + torch.arange(levels + 1).double() - 0.5
        lower = (probs[..., None] * 0.5 * torch.erfc((means[..., None] - edges) / (scales[..., None] * 2 ** 0.5))).sum(1)
        lower[:, 0], lower[:, -1] = 0, 1
        assert (t[:, : levels + 1] / 2 ** L.BITS - lower).abs().max() < (levels + 2) / 2 ** L.BITS
        level = (torch.round(mean + wide * torch.randn(n, 1, generator=g)).long() - lo).clamp(0, levels - 1)
        start = torch.gather(t, 1, level)
        freq = torch.gather(t, 1, level + 1) - start
        bits, ideal = bits - float(torch.log2(freq / 2 ** L.BITS).sum()), ideal - float(torch.log2((torch.gather(lower, 1, level + 1) - torch.gather(lower, 1, level)).clamp_min(2 ** -16)).sum())
        enc.block(start[:, 0].numpy(), freq[:, 0].numpy())
        blocks.append((t, level[:, 0]))
    data = enc.bytes()
    assert bits / 8 <= len(data) <= bits / 8 + 8 * lanes + 8 and abs(bits / ideal - 1) < 0.01
    dec = L.Decoder(len(data) + 100, lanes, "cpu")
    for _ in range(2):                                                  # (a second file goes into the same tensors)
        dec.load(data)
        for t, level in blocks:
            n = len(t)
            more = -n % lanes
            got = dec.block(torch.cat([t, t[-1:].expand(more, -1)]), torch.arange(n + more) < n)
            assert torch.equal(got[:n], level) and not got[n:].any()
        dec.done()
    dec.load(data)
    with pytest.raises(AssertionError):
        dec.done()


@pytest.mark.parametrize("stream,local,letters,errors", [("fea", False, "", True), ("geo", False, "", True), ("fea", True, "", True), ("geo", True, "", True), ("feq", True, "", True),
                                                         ("geo", False, "T", True), ("feq", True, "T", True), ("geo", True, "AJT", True), ("fea", True, "AJ", True),
                                                         ("fea", True, "AT", False), ("feq", True, "AT", False), ("geo", True, "AT", False)])
def test_fcgs_quick_codec_steps_code_the_rows(stream, local, letters, errors, monkeypatch):
    """gsclab.fcgs_quick_codec's Steps between Writing and Reading, on made-up features in three files (the last one short, its places filled with the rows of the file
    before): every block's mixture is the whole row's, though the decoder is shown a group's features only when the groups before are decoded; the symbols come back
    from the ranges and the lanes; the size is that of the mixtures. The same for the refined heads (`letters`), whose third stage changes the tables, and for
    the heads that read the candidates' symbols without FM's errors on them (not `errors`), for which the Steps keep no room for the errors."""
    import numpy as np
    import torch

    from gsclab import fcgs_quick_codec as Q
    from gsclab import fcgs_third_stage as TS
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_error_memory import LIVE
    from gsclab.fcgs_refined_reader import RefinedReader

    monkeypatch.setattr(Q, "LANES", 32)
    f, x, g = _combined_rows(stream, seed=3)
    n, x = 700, x.float()
    f.update(lay=torch.randn(len(x), 24, generator=g), apart=torch.cat([torch.randn(len(x), 64, 6, generator=g), torch.rand(len(x), 64, 4, generator=g)], -1))
    if stream == "geo":
        f.update(like=36 * torch.rand(len(x), 64, 4, generator=g) ** 3, hue=torch.randn(len(x), 48, generator=g).clamp(-3, 3))
    kw = dict(seed=2, past=True, block=1, alone=True, colour=stream == "geo", around=True, local=local)
    r = RefinedReader(stream, "att", errors, True, letters, **kw) if letters else CombinedReader(stream, "att", errors, True, **kw)
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.03 * torch.randn(p.shape, generator=g))
    r.requires_grad_(False)
    live, q = torch.tensor(LIVE[stream]), 0.01 * torch.arange(1, 1 + max(LIVE[stream]) + 1)
    if "T" in letters:
        moves = r.moved(TS.middle(*TS.edges_of(x, *r(f, x))))
        assert (moves[0].abs() > 0.02).float().mean() > 0.2             # (it does something)
    values = torch.zeros(n, len(q))
    values[:, live] = x[:n] * q[live]
    files, whole = [(0, 256), (256, 512), (512, n)], r(f, x)
    room = Q.Room(1 << 20, torch.device("cpu"))                         # the writer's tensors lie where another stream's were (full of numbers that are none)

    def run(side, streams, writes: bool) -> torch.Tensor:
        steps, out = Q.Steps(r, 256, False, None, room if writes else None), []
        for block in room.blocks if writes else ():
            block.fill_(255)
        steps.begin()
        side.open(stream, streams, files)
        for a, b in files:
            steps.file(b - a, False)
            side.file(steps, torch.arange(a, b), b - a)
            for j, blocks in enumerate(steps.blocks):
                now = {k: v[a:b].clone() for k, v in f.items() if j == 0 or k in ("m", "ls", "lw", "y")}
                later = r.col.group > j                                 # what is not known yet
                for key in ("m", "ls", "lw"):
                    now[key][:, later] = 0.7
                now["y"][:, j + 1:] = -0.3
                steps.show(now, 0)
                steps.group(j)
                for k in blocks:
                    steps.net(k)
                    c = r.by_block.here[k].start
                    assert all(torch.allclose(m[: b - a], w[a:b, c], rtol=1e-3, atol=1e-3) for m, w in zip(steps.mix, whole)), (a, k)
                    assert len(steps.mix) == (5 if "T" in letters else 3)
                    if "T" in letters:
                        assert all(torch.allclose(m[: b - a], w[a:b, c], rtol=1e-2, atol=1e-2) for m, w in zip(steps.mix[3:], moves)), (a, k)
                    side.block(stream, steps, k, b - a)
                    steps.take(k)
            if writes:
                side.end_file(b - a)
            out.append(steps.symbols[: b - a].clone())
        side.close()
        for k in ("e", "lk"):                                           # (2 bytes for all the zeros that stand there, or a number for each)
            assert steps.shown[k].shape == f[k][:256].shape and (steps.shown[k].stride() == (0, 0, 0)) == (not errors), k
        return torch.cat(out)

    streams, writing = {}, Q.Writing({stream: values}, {stream: (q, live)}, torch.device("cpu"), None)
    assert torch.equal(run(writing, streams, True), x[:n])
    assert len(room.blocks) > 1 and sum(len(b) for b in room.blocks) < 100 << 20
    assert torch.equal(run(Q.Reading(len(streams[stream]), torch.device("cpu"), None), streams, False), x[:n])
    coded = sum(float((16 - np.log2(v)).sum()) for v in writing.coder.freqs)
    assert coded <= 8 * len(streams[stream]) <= coded + 8 * 8 * 32 + 64
    assert coded < 1.01 * float(r.bits(f, x)[:n].sum())                 # (less: what a mixture leaves beyond a file's range goes to its outermost symbols)
    side = {k: bytes(range(i)) for i, k in enumerate(Q.SIDE)}
    parts = [{**side, **{k: b"" for k in Q.MAIN}, **streams}, {**side, **{k: b"x" for k in Q.MAIN}}]
    data = Q.pack("E092:R.EPADKG.att", bytes(range(8)), 0.0004, 8192, parts)
    c = Q.unpack(data)
    assert c["parts"] == parts and (c["arm"], c["model_id"], c["lam"], c["piece"], c["search"]) == ("E092:R.EPADKG.att", bytes(range(8)), 0.0004, 8192, "card")
    assert Q.unpack(Q.pack("a", bytes(8), 0.0016, 8192, parts, "trees"))["search"] == "trees"
    assert c["ledger"]["total"] == len(data) == sum(v for k, v in c["ledger"].items() if k != "total")
    with pytest.raises(AssertionError):
        Q.unpack(data + b"x")


@pytest.mark.parametrize("stream,letters,own,words", [("geo", "AT", False, {"mean": 1, "apart": 1}), ("fea", "", True, {"mean": 1, "thin": 64, "replay": 1}), ("feq", "T", True, {"last": 1}),
                                                       ("geo", "", True, {})])
def test_fcgs_quick_codec_steps_of_a_head_that_learns(stream, letters, own, words, monkeypatch):
    """gsclab.fcgs_quick_codec's Steps with a head that goes on learning between two files: what one side writes the other reads, each beginning a scene with the trained weights and learning on
    what it has decoded; the encoder's tensors lie in a Room, the decoder's do not. The coded size follows the learner's own mixtures of the rows, and it ends with the weights that a learner gets
    which is shown the same rows without a codec. As in a scene, the first file's rows have no candidates and say so, and the later ones say nothing about it."""
    import torch

    import numpy as np

    from gsclab import fcgs_quick_codec as Q
    from gsclab import fcgs_replay as RP
    from gsclab.fcgs_combined_reader import covered
    from gsclab.fcgs_error_memory import LIVE

    monkeypatch.setattr(Q, "LANES", 32)
    head, f, x, out, steps_of, _ = _late_case(stream, letters, own=own)
    f.pop("bare")
    hidden = covered({k: v[:64] for k, v in f.items()})
    f = {k: torch.cat([hidden[k], v[64:]]) for k, v in f.items()}
    shown = lambda a, b: {**{k: v[a:b].clone() for k, v in f.items()}, **({"bare": torch.ones(b - a)} if a == 0 else {})}  # noqa: E731
    n, cpu, live = len(x), torch.device("cpu"), torch.tensor(LIVE[stream])
    q = torch.ones(1 + max(LIVE[stream]))
    q[live] = steps_of
    values = torch.zeros(n, len(q))
    values[:, live] = x * q[live]
    files, stages = [(0, 64), (64, 128), (128, 192)], [(0, 128), (128, 192)]
    make = lambda: RP.ReplayingReader(head, {"head": 1e-2, "fm": 3e-3, **words}, 64, step=32, rows=16, heads_out=out, kept=100)  # noqa: E731
    r, plain = make(), make()

    def run(r, steps, side, streams) -> torch.Tensor:
        got = []
        assert steps.regression and isinstance(r.known, RP.Decoded)     # (the learner's store of decoded rows keeps its name)
        r.begin_stream(0, steps_of)
        steps.begin()
        side.open(stream, streams, files)
        for a, b in files:
            steps.file(b - a, a == 0)
            side.file(steps, torch.arange(a, b), b - a)
            for j, blocks in enumerate(steps.blocks):
                steps.show({k: v for k, v in shown(a, b).items() if j == 0 or k in ("m", "ls", "lw", "y")}, 0)
                steps.group(j)
                for k in blocks:
                    steps.net(k)
                    side.block(stream, steps, k, b - a)
                    steps.take(k)
            if isinstance(side, Q.Writing):
                side.end_file(b - a)
            got.append(steps.symbols[: b - a].clone())
            first, end = next(s for s in stages if s[0] <= a < s[1])
            steps.teach(r, b - a, a - first, end - first)
        side.close()
        return torch.cat(got)

    with torch.no_grad():
        streams, writing, room, other = {}, Q.Writing({stream: values}, {stream: (q, live)}, cpu, None), Q.Room(1 << 20, cpu), make()
        steps = Q.Steps(r, 64, False, None, room)
        assert torch.equal(run(r, steps, writing, streams), x)
        first = dict(streams)
        for block in room.blocks:                                       # (another stream has had the room meanwhile)
            block.fill_(255)
        assert torch.equal(run(r, steps, writing, streams), x) and streams == first      # (another scene begins anew: the same bytes)
        assert torch.equal(run(other, Q.Steps(other, 64, False, None), Q.Reading(len(streams[stream]), cpu, None), streams), x)
        plain.begin_stream(0, steps_of)
        bits = []
        for a, b in files:
            bits.append(float(plain.bits(shown(a, b), x[a:b]).sum()))
            s = next(s for s in stages if s[0] <= a < s[1])
            plain.follow(shown(a, b), x[a:b], a - s[0], s[1] - s[0])
        still = sum(float(head.bits(shown(a, b), x[a:b]).sum()) for a, b in files)
        ends, start = plain.state_dict(), {k: v for k, v in make().state_dict().items()}
        assert all(torch.allclose(v, ends[k], atol=1e-6) for side in (r, other) for k, v in side.state_dict().items())
        assert any(not torch.equal(v, start[k]) for k, v in ends.items())
    coded = sum(float((16 - np.log2(v)).sum()) for v in writing.coder.freqs)
    assert abs(sum(bits) - still) > 1e-3 * still                        # (it has learnt something)
    assert coded < 1.02 * sum(bits)


def test_fcgs_combined_codec_keeps_no_errors_for_heads_that_do_not_read_them():
    """gsclab.fcgs_combined_codec's NothingKept in the place of a part's record and of the earlier parts': it takes what they are given, and the features find zeros of their shape, for candidates of the
    part and of earlier parts alike. The heads that need the record: those with FM's errors at the candidates (`own`), and a refined one with the judge J."""
    import numpy as np
    import torch

    from gsclab import fcgs_combined_codec as CC
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_error_memory import Kept
    from gsclab.fcgs_refined_reader import RefinedReader

    kw = dict(seed=0, past=True, block=1, alone=True, colour=True, around=True, local=True, hidden=16)
    heads = {(own, letters): RefinedReader("geo", "att", own, True, letters, **kw) if letters else CombinedReader("geo", "att", own, True, **kw)
             for own in (True, False) for letters in ("", "AT", "AJT")}
    assert {k for k, r in heads.items() if CC.reads_errors(r)} == {(True, ""), (True, "AT"), (True, "AJT"), (False, "AJT")}
    cpu, rows, C = torch.device("cpu"), 50, 8
    kept, earlier, x = CC.NothingKept(C, cpu), CC.NothingKept(C, cpu), torch.randn(rows, C)
    assert kept.write(torch.arange(rows), slice(None), x, x, x) is None and earlier.add(kept.e, kept.lk) is None
    real, before = Kept(rows, C, cpu), SE.KeptScene()
    real.write(torch.arange(rows), slice(None), x, 0 * x, x)
    before.add(real.e, real.lk)
    i, bank = np.random.default_rng(0).integers(rows, size=(20, 64)), np.random.default_rng(1).random((20, 64)) < 0.3
    for found in ({"i": i}, {"i": i, "bank": bank}, {"i": i, "bank": np.zeros_like(bank)}):
        for a, b in zip(SE.kept_at(found, kept, earlier, cpu), SE.kept_at(found, real, before, cpu)):
            assert a.shape == b.shape == (20, 64, C) and a.dtype == b.dtype == torch.float16 and not a.any() and b.any()


def test_fcgs_quick_codec_streams_take_turns_in_one_memory():
    """A Room gives every turn the same bytes from the first on, tensors that do not overlap within a turn, and blocks that stay where they are when a later turn needs more."""
    import torch

    from gsclab import fcgs_quick_codec as Q

    room = Q.Room(4096, torch.device("cpu"))
    first = room.turn()
    a, b, c = first((10, 3)), first((100,), torch.int64), first((2500,), torch.uint8)
    assert len(room.blocks) == 1 and [t.dtype for t in (a, b, c)] == [torch.float32, torch.int64, torch.uint8] and not any(t.any() for t in (a, b, c))
    a.fill_(1), b.fill_(2), c.fill_(3)
    assert (a == 1).all() and (b == 2).all() and (c == 3).all()
    second = room.turn()
    d, e = second((5, 2)), second((2000, 4))
    assert d.data_ptr() == a.data_ptr() == room.blocks[0].data_ptr() and len(room.blocks) == 2 and not d.any() and e.numel() == 8000 and len(room.blocks[1]) == 1 << 24
    at = [x.data_ptr() for x in room.blocks]
    third = room.turn()
    f, g = third((6000,)), third((900,))                                # too large for the first block; the next one has room there again
    assert f.data_ptr() == at[1] and g.data_ptr() == at[0] and [x.data_ptr() for x in room.blocks] == at


@pytest.mark.parametrize("stream,bare", [("feq", False), ("geo", True)])
def test_fcgs_block_reader_goes_through_the_regression_channel_by_channel(stream, bare):
    """gsclab.fcgs_block_reader against gsclab.fcgs_local: the factors are the same to the bit when they are made for as many rows at once; the places and widths that come channel after
    channel are Relations.predict's (up to rounding), for rows without candidates too; the head shares its parameters with the one it is made of, whose whole-row answers it gives."""
    import torch

    from gsclab import fcgs_block_reader as B
    from gsclab.fcgs_combined_reader import CombinedReader

    f, x, g = _combined_rows(stream, seed=5)
    n, x = 96, x[:96].float()
    f = {k: v[:n] for k, v in f.items()}
    f.update(lay=torch.randn(n, 24, generator=g), apart=torch.cat([torch.randn(n, 64, 6, generator=g), torch.rand(n, 64, 4, generator=g)], -1))
    if stream == "geo":
        f.update(like=36 * torch.rand(n, 64, 4, generator=g) ** 3, hue=torch.randn(n, 48, generator=g).clamp(-3, 3))
    if bare:
        f["bare"] = (torch.arange(n) % 3 == 0).float()
    r = CombinedReader(stream, "att", True, True, seed=2, past=True, block=1, alone=True, colour=stream == "geo", around=True, local=True)
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    r.requires_grad_(False)
    r.bare = bare
    b = B.blockwise(r)
    assert type(b) is B.BlockReader and all(u is v for u, v in zip(r.parameters(), b.parameters())) and B.blockwise(CombinedReader(stream, "net", True, True)).__class__ is CombinedReader
    with torch.no_grad():
        shown, s = r.read(f)
        known = shown["_local"]
        P, mean, total = B.spread(r.relations, shown, s["e"], s["lk"], r.turns)
        assert torch.equal(B.factor(P), known["L"].reshape(P.shape)) and torch.equal(mean, known["mean"]) and torch.equal(total, known["total"])
        whole, t = r(f, x), r.evidence(f, s, r.mixture(shown, s, r.by_group, wide=True), x, slice(None))["t"]
        places, widths = r.relations.predict(known, t, r.turns)
        b.hold(n, x.device)
        ev = b.begin(n, x.device)
        b.gather(f, ev)
        for j in range(len(r.col.here)):
            now = b.group(f, j)
            for k in [k for k, u in enumerate(b.by_block.group.tolist()) if u == j]:
                c = b.by_block.here[k].start
                place, width = (v[:, 0] for v in b.so_far(ev, k, now["f"])["local"])
                assert torch.allclose(place, places[:, c], rtol=1e-3, atol=2e-3) and torch.allclose(width, widths[:, c], rtol=1e-3, atol=2e-3), (j, k)
                assert all(torch.allclose(m[:, 0], w[:, c], rtol=2e-3, atol=2e-3) for m, w in zip(b.block(now, ev, k), whole)), (j, k)
                b.decoded(now, ev, k, x[:, c: c + 1])
        assert all(torch.equal(a, w) for a, w in zip(b(f, x), whole)) and b.local


@pytest.mark.parametrize("stream,letters,learnt", [("fea", "AT", False), ("feq", "", False), ("geo", "AT", False), ("fea", "AT", True), ("feq", "AT", True), ("geo", "", True)])
def test_fcgs_block_reader_of_a_head_that_reads_symbols_only(stream, letters, learnt):
    """A head without FM's errors at the candidates measures them from the row's own prediction, which a decoder has up to the channel group it comes to: asked group by group, with
    numbers of no meaning in the later groups' places, it gives the whole rows' mixtures. So does one that has learnt on some rows (`learnt`), whose correction of FM moves that prediction."""
    import torch

    from gsclab import fcgs_block_reader as B
    from gsclab import fcgs_replay as RP

    head, f, x, out, q, _ = _late_case(stream, letters, own=False)
    r = head
    if learnt:
        r = RP.ReplayingReader(head, {"head": 3e-3, "fm": 3e-3, "mean": 1}, 64, step=32, rows=16, heads_out=out, kept=100)
        r.begin_stream(0, q)
        for at in (0, 64):
            r.follow({k: v[at: at + 64] for k, v in f.items()}, x[at: at + 64], at, 128)
    with torch.no_grad():
        if learnt:
            assert (r.corrected(f)["m"] - f["m"]).abs().max() > 0.05    # (it does something)
        whole, asked = r(f, x), B.blockwise(r)
        asked.hold(len(x), x.device)
        ev = asked.begin(len(x), x.device)
        for j in range(len(head.col.here)):
            later, now = (head.col.group > j)[None, :, None], {**f, "y": f["y"].clone()}
            now.update({k: torch.where(later, 0.7, f[k]) for k in ("m", "ls", "lw")})
            now["y"][:, j + 1:] = -0.3
            asked.gather(now, ev, j)
            g = asked.group(now, j)
            for k in [k for k, u in enumerate(head.by_block.group.tolist()) if u == j]:
                c = head.by_block.here[k].start
                assert all(torch.allclose(m[:, 0], w[:, c], rtol=3e-3, atol=3e-3) for m, w in zip(asked.block(g, ev, k), whole)), (j, k)
                asked.decoded(g, ev, k, x[:, c: c + 1])


@pytest.mark.parametrize("grid", [False, True])
def test_fcgs_near_finds_what_the_trees_find(grid):
    """The card's search against the KD-trees: a stream of 60,000 rows on wrinkled surfaces with a few far away, four stages, sub-stages, and earlier parts. On a coarse grid
    distances are often equal: the same distances then, and of equal ones the lower index."""
    import numpy as np
    import torch

    from gsclab import fcgs_near as N
    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_scene_memory as SM
    from gsclab import fcgs_sites as FS

    rng = np.random.default_rng(5)

    def surface(n):
        u = rng.uniform(-1, 1, (n, 2)) * rng.choice([0.05, 0.3, 1.0], (n, 1))
        p = np.stack([u[:, 0], u[:, 1], 0.2 * np.sin(5 * u[:, 0]) + rng.normal(0, 0.004, n)], 1)
        p[rng.choice(n, n // 500, replace=False)] *= 30
        return np.round(p * 400) / 400 if grid else p

    n, cum = 60_000, [0, 10_000, 20_000, 40_000, 60_000]
    xyz, bank = surface(n), surface(90_000)
    files = [(a, min(a + 4096, cum[g + 1])) for g in range(4) for a in range(cum[g], cum[g + 1], 4096)]
    for view, reach in ((None, SE.Reach("geo", bank=False, chunk=4096)), (SM.BankView(bank, torch.zeros(len(bank), 1, dtype=torch.int16)), SE.Reach("geo", chunk=4096)),
                        (None, SE.Reach("geo", bank=False, grow=None, chunk=4096))):
        inner = SE.ReachPositions(torch.from_numpy(xyz), cum, reach) if reach.grow is not None else SE.Positions(torch.from_numpy(xyz), cum)
        pos = SE.ScenePositions(inner, view)
        card = N.OnCard(pos, files, 64, "cpu")
        asked = 0
        for a, b in files:
            rows = np.arange(a, b)
            want = pos.near(rows, 64)
            found, offsets = card.get()
            assert (found["valid"] == want["valid"]).all() and (found["stage"] == want["stage"]).all()
            if not want["valid"].any():
                assert (found["i"] == -1).all() and not offsets.any()
                continue
            asked += b - a
            assert np.allclose(found["d2"], want["d2"], rtol=1e-12, atol=1e-18)
            assert np.allclose((offsets ** 2).sum(-1), found["d2"], rtol=1e-9, atol=1e-18)
            if grid:
                same = (found["d2"][:, 1:] == found["d2"][:, :-1]) & (found["bank"][:, 1:] == found["bank"][:, :-1])
                assert (found["i"][:, 1:] > found["i"][:, :-1])[same].all()
                assert not (found["bank"][:, :-1] & ~found["bank"][:, 1:] & (found["d2"][:, 1:] == found["d2"][:, :-1])).any()
            else:
                for key in ("i", "gap", "bank"):
                    assert (found[key] == want[key]).all(), key
                assert np.array_equal(offsets, pos.offsets(rows, want))
        assert asked >= (n if view is not None else n - 10_000 if reach.grow is None else n - 4096)
    want, got = FS.sites(xyz), N.surroundings(xyz, "cpu")
    assert set(want) == set(got) and all(got[k].dtype == want[k].dtype and got[k].shape == want[k].shape for k in want)
    assert torch.equal(got["world"], want["world"]) and torch.allclose(got["size"][:, :3], want["size"][:, :3], atol=2e-4)
    if not grid:                                                         # (equal distances: another of the same distance may be the sixteenth, and the shape of the sixteen changes)
        assert torch.allclose(got["size"], want["size"], atol=2e-4) and (got["own"].float() - want["own"].float()).abs().max() < 0.02
        for key in ("normal", "main"):
            assert ((got[key] * want[key]).sum(1).abs() > 0.999).float().mean() > 0.999, key
    blocks = N.Blocks(torch.from_numpy(xyz[:50]))                        # fewer points than two blocks hold
    d, i = blocks.near(torch.from_numpy(xyz[100:103]), 50)
    assert (torch.sort(i, 1).values == torch.arange(50)).all() and (d[:, 1:] >= d[:, :-1]).all()


@pytest.mark.parametrize("stream,local", [("fea", False), ("feq", False), ("geo", False), ("feq", True), ("geo", True)])
def test_fcgs_refined_reader_starts_as_the_head_and_reads_only_decoded_symbols(stream, local):
    """gsclab.fcgs_refined_reader: with its new weights at 0 every variant is the head it refines; with any weights a channel's bits do not depend on a symbol decoded later, and
    the codec's way, block by block, gives the same mixtures."""
    import torch

    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_error_memory import mixture_bits
    from gsclab.fcgs_refined_reader import RefinedReader, between, score

    f, x, g = _combined_rows(stream, seed=9)
    f["stats"] = torch.cat([f["stats"], torch.rand_like(f["stats"][..., :1])], -1)                  # (the memory R tells five gaps and four stages apart)
    f.update(lay=torch.randn(len(x), 24, generator=g), apart=torch.cat([torch.randn(len(x), 64, 6, generator=g), torch.rand(len(x), 64, 4, generator=g)], -1))
    if stream == "geo":
        f.update(like=36 * torch.rand(len(x), 64, 4, generator=g) ** 3, hue=torch.randn(len(x), 48, generator=g).clamp(-3, 3))
    kw = dict(gaps=5, seed=2, past=True, block=1, alone=True, colour=stream == "geo", around=True, local=local)
    base = CombinedReader(stream, "att", True, True, **kw)
    with torch.no_grad():
        want = base.bits(f, x)
        for letters in ("A", "J", "T", "AJT"):
            r = RefinedReader(stream, "att", True, True, letters, **kw)
            got = r.bits(f, x)
            assert torch.allclose(got, want, rtol=1e-3, atol=2e-2), (letters, float((got - want).abs().max()))          # (T: one part in a thousand in single precision)
        wide = RefinedReader(stream, "att", True, True, "W", **kw)
        assert wide.net[0].out_features == 2 * base.net[0].out_features and torch.isfinite(wide.bits(f, x)).all()
        for letters in ("A", "J", "T", "AJT", "AJTW"):
            r = RefinedReader(stream, "att", True, True, letters, **kw)
            for p in r.parameters():
                p.add_(0.03 * torch.randn(p.shape, generator=g))
            bits, order = r.bits(f, x), r.by_block.of
            for turn in (0, len(order) // 2, len(order) - 1):            # another symbol at the channel decoded at this turn
                other = x.clone().float()
                other[:, order == turn] += torch.where(torch.rand(len(x), 1, generator=g) < 0.5, -3.0, 4.0)
                now = r.bits(f, other)
                assert torch.equal(now[:, order < turn], bits[:, order < turn]), (letters, turn)
                assert turn == len(order) - 1 or not torch.allclose(now[:, order > turn], bits[:, order > turn], atol=1e-4), (letters, turn)
            whole, ev, shown = r(f, x), r.begin(len(x), "cpu"), []
            for j in range(len(r.by_group.here)):
                fj = {k: v.clone() for k, v in f.items()}                # (what the decoder does not have yet)
                for key in ("m", "ls", "lw", "A", "h"):
                    fj[key][:, r.col.group > j] = 0.7
                for key in ("y", "stats", "lw_all", "logw"):
                    fj[key][:, j + 1:] = -0.3
                now = r.group(fj, j)
                for b in [b for b, k in enumerate(r.by_block.group.tolist()) if k == j]:
                    shown.append((r.by_block.here[b], r.block(now, ev, b)))
                    r.decoded(now, ev, b, x[:, r.by_block.here[b]].float())
            for here, got in shown:
                assert all(torch.allclose(a, w[:, here], rtol=2e-3, atol=2e-3) for a, w in zip(got, whole)), (letters, here)
        # the normal scores: the mass between two edges is the mixture's, and a mixture of one Gaussian gives back the distance from its mean
        m, s, p = (t[:8, :3] for t in base(f, x))
        at = x[:8, :3].float()
        low, high = score(at - 0.5, m, s, p), score(at + 0.5, m, s, p)
        want = 2.0 ** -mixture_bits(at, m, s, p)
        assert torch.allclose(between(low, high)[want > 1e-6], want[want > 1e-6], rtol=2e-2)
        one = torch.linspace(-5, 5, 21)[None]
        assert torch.allclose(score(2 * one + 1, torch.ones(1, 21, 1), torch.full((1, 21, 1), 2.0), torch.ones(1, 21, 1)), one, atol=2e-3)


@pytest.mark.parametrize("stream", ["fea", "geo"])
def test_fcgs_third_stage_as_cumulative_probabilities(stream):
    """gsclab.fcgs_third_stage: the bits asked of a head with a third stage are its own, the probabilities at a symbol's edges leave its bin the same mass; a channel asked alone is
    moved as among all; the probabilities rise from level to level; a head without the stage is asked as ever, one that goes on learning with what it has learnt."""
    import torch

    from gsclab import fcgs_passes
    from gsclab import fcgs_third_stage as TS
    from gsclab.fcgs_head_learning import LearningReader
    from gsclab.fcgs_refined_reader import RefinedReader

    f, x, g = _combined_rows(stream, seed=9)
    x = x.float()
    f.update(lay=torch.randn(len(x), 24, generator=g), apart=torch.cat([torch.randn(len(x), 64, 6, generator=g), torch.rand(len(x), 64, 4, generator=g)], -1))
    if stream == "geo":
        f.update(like=36 * torch.rand(len(x), 64, 4, generator=g) ** 3, hue=torch.randn(len(x), 48, generator=g).clamp(-3, 3))
    kw = dict(seed=2, past=True, block=1, alone=True, colour=stream == "geo", around=True)
    r, plain = RefinedReader(stream, "att", True, True, "AT", **kw), RefinedReader(stream, "att", True, True, "A", **kw)
    with torch.no_grad():
        for p in [*r.parameters(), *plain.parameters()]:
            p.add_(0.03 * torch.randn(p.shape, generator=g))
    r.requires_grad_(False)
    q = 0.1 * torch.arange(1, r.C + 1)
    bits, edges = TS.answer(r, f, x, q)
    assert torch.allclose(bits, r.bits(f, x), atol=1e-4)
    seen = bits < 10
    assert seen.float().mean() > 0.5 and torch.allclose(-torch.log2((edges[1] - edges[0])[seen]), bits[seen], atol=5e-3)
    assert not torch.allclose(bits, fcgs_passes.answer(r, f, x, q)[0], atol=0.05) and TS._plain is fcgs_passes.answer
    mix = r(f, x)
    scores = TS.middle(*TS.edges_of(x, *mix))
    shift, stretch = r.moved(scores)
    for c in range(r.C):
        known = torch.where(r.earlier[c] > 0, scores, torch.full_like(scores, 7.0))                  # (what is not decoded yet)
        a, b = TS.moved_one(r, known, c)
        assert torch.allclose(a, shift[:, c], atol=1e-4) and torch.allclose(b, stretch[:, c], rtol=1e-4), c
    steps = TS.warped(torch.linspace(0, 1, 10_001).expand(6, -1), torch.tensor([-3.0, 0, 3, -3, 0, 3])[:, None], torch.tensor([0.14, 0.14, 0.14, 7.3, 1, 7.3])[:, None])
    assert (steps.diff(dim=1) >= 0).all() and steps.min() >= 0 and steps.max() <= 1 and torch.allclose(steps[4], torch.linspace(0, 1, 10_001), atol=1e-4)
    assert not TS.has_third(plain) and torch.equal(TS.answer(plain, f, x, q)[0], fcgs_passes.answer(plain, f, x, q)[0])
    learning = LearningReader(r, {"head": 1e-2}, 64, step=32, rows=16)
    learning.begin_stream(0)
    f = {**f, "bare": torch.zeros(len(x))}
    learning.follow({k: v[:64] for k, v in f.items()}, x[:64], 0, 64)
    assert TS.has_third(learning) and torch.allclose(TS.answer(learning, f, x, q)[0], learning.reader.bits(f, x), atol=1e-4) and not torch.allclose(TS.answer(learning, f, x, q)[0], bits, atol=1e-3)


def test_fcgs_refined_train_makes_and_asks_its_variants(monkeypatch):
    """gsclab.fcgs_refined_train: a name with letters after a + is E092's arm with them, shared over the streams as E092's arms are; the bits asked of an arm with a third stage are
    that stage's, those of the others the mixture's."""
    import pytest
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_refined_train as RT
    from gsclab.fcgs_combined_reader import CombinedReader
    from gsclab.fcgs_error_memory import Columns
    from gsclab.fcgs_refined_reader import RefinedReader

    cfg = {"hidden": 64, "rep": 48, "emb": 16, "heads": 4, "key_dim": 16, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "bare": True}
    monkeypatch.setattr(CT, "reader_of", RT.reader_of)
    readers = CT.readers_of(["EPADKG.att", "EPADG.att+T", "EPADKG.att+T", "EPADKGL.att+AJ", "VPADKGL.att+T"], "R", 1, cfg)
    base, blind, third, two, values = readers.values()
    assert all(type(values[s]) is RefinedReader and not values[s].own and values[s].local and values[s].letters == "T" and third[s].own and two[s].own for s in values)
    with pytest.raises(AssertionError):                                  # (the judge reads the candidates' own errors)
        RT.reader_of("VPADKGL.att+J", "geo", "R", 1, cfg)
    assert third["feq"] is blind["feq"] and third["geo"] is not blind["geo"] and third["geo"].colour and not blind["geo"].colour
    for s in ("fea", "feq", "geo"):
        assert type(base[s]) is CombinedReader and type(third[s]) is type(two[s]) is RefinedReader and (third[s].letters, two[s].letters) == ("T", "AJ")
        assert third[s].bare and third[s].gaps == 5 and third[s].net[0].out_features == 64 and torch.equal(third[s].net[-1].weight, base[s].net[-1].weight)
        assert two[s].local and not third[s].local
    f, x, g = _combined_rows("geo", seed=9)
    f["stats"] = torch.cat([f["stats"], torch.rand_like(f["stats"][..., :1])], -1)
    f.update(lay=torch.randn(len(x), 24, generator=g), apart=torch.cat([torch.randn(len(x), 64, 6, generator=g), torch.rand(len(x), 64, 4, generator=g)], -1),
             like=36 * torch.rand(len(x), 64, 4, generator=g) ** 3, hue=torch.randn(len(x), 48, generator=g).clamp(-3, 3))
    q = torch.ones(len(Columns("geo").live))
    with torch.no_grad():
        third["geo"].lin_third.add_(0.1)
        bits, edges = RT.answer(third["geo"], f, x.float(), q)
        assert torch.equal(bits, third["geo"].bits(f, x.float())) and not torch.equal(bits, RT._answer(third["geo"], f, x.float(), q)[0]) and edges.shape == (2, *x.shape)
        assert torch.equal(RT.answer(base["geo"], f, x.float(), q)[0], base["geo"].bits(f, x.float()))


def _made_up_file(gaussians: int, level: float, main: dict) -> dict:
    """A record of gsclab.fcgs_rate_files as the rapid codec's ledger makes it: `main` = the bytes of fea, feq, geo; the rest grows with the scene and the rate's level."""
    one = round(gaussians * level)
    ledger = {"header": 40, "lengths": 9, "xyz": 2 * gaussians, "sides": 30, "mask": gaussians // 10, "fea_hyp": 50, "feq_hyp": 50, "geo_hyp": 50, **{s: round(one * b) for s, b in main.items()},
              "apart": 7, "ranges": 800, "lanes": 4096}
    return {"bytes": sum(ledger.values()), "ledger": {"total": sum(ledger.values()), **ledger}, "gaussians": gaussians}


def test_fcgs_carried_analysis_reads_the_experience_in_both_orders():
    """gsclab.analysis.fcgs_carried on made-up files: the windows follow each run's own order, the scenes after the 50th of two opposite orders are every scene once, and the note's words follow its
    lines."""
    import math

    import pytest

    from gsclab.analysis import fcgs_carried as A

    assert [A.enough(g) for g in ([-0.4, 0.1], [-0.9, -0.2, -0.4], [-0.1, -0.6, -0.2], [-0.1, -0.7])] == [1, 2, 3, None]
    assert "十数" in A.reading_of_n(2) and "3番目" in A.reading_of_n(3) and "足りない" in A.reading_of_n(None)
    words = [A.reading_of_a({"mean": m, "se": 0.1}) for m in (0.9, 0.2, -0.2, -0.9, 0.6, -0.45)]
    assert [w[-9:] for w in words] == [w[-9:] for w in ("経験だけで育った頭のほうが、はっきり小さく書ける", "外で学習した頭と、同じところまで来る", "外で学習した頭と、同じところまで来る", "外で学習した頭には、届かない", "境目にある", "境目にある")]
    sids, bytes_of = [f"s{i:03d}" for i in range(100)], lambda i: {"fea": 1.0 + 0.001 * i, "feq": 2.0, "geo": 3.0}                    # noqa: E731
    made = lambda i, less: _made_up_file(1000000 + 1000 * i, 1.0, {k: v * (1 - less / 100) for k, v in bytes_of(i).items()})            # noqa: E731
    run = lambda order, less: {"scenes": {sids[i]: made(i, less(n, i)) for n, i in enumerate(order)}, "all_equal": True, "fcgs_equal": True}       # noqa: E731
    orders = {0: range(100), 1: range(99, -1, -1)}
    others = {ref: {s: run(orders[0], lambda n, i, v=v: v) for s in (0, 1)} for ref, v in (("still", -0.8), ("learning", 0.0), ("fresh", -2.0))}
    runs = {**others, "carried": {s: run(o, lambda n, i: -2.0 * math.exp(-n / 8)) for s, o in orders.items()},
            "onward": {s: run(o, lambda n, i: 0.2 + 0.05 * (i % 3) * (n > 0)) for s, o in orders.items()}}
    d = A.against(runs, "carried", "learning")
    assert [sid for sid, _ in d[1]][:2] == ["s099", "s098"] and d[0][0][1] == pytest.approx(-2.0, abs=0.01) and d[1][0][1] == pytest.approx(-2.0, abs=0.01)
    w = A.windows(d)
    assert len(w) == 10 and w[0]["n"] == 20 and w[0]["mean"] == pytest.approx(sum(-2.0 * math.exp(-n / 8) for n in range(10)) / 10, abs=0.01)
    late = A.late(d)
    assert set(late[0]) | set(late[1]) == set(sids) and len(late[0]) == len(late[1]) == 50
    text = "\n".join(A.lines(runs, {"carried": {0: run(range(10), lambda n, i: 0.0)}, "onward": {}}))
    assert "十数シーンの経験で足りる" in text and "同じところまで来る" in text and "少し伸びる" in text and "`fresh`と同じ：2/2" in text and "順に10シーン" in text
    with pytest.raises(AssertionError, match="opposite"):
        A.late({s: d[0] for s in (0, 1)})
    assert "まだない" in "\n".join(A.lines({a: {} for a in (*A.ARMS, *A.REFERENCES)}))
    assert "H102" not in "\n".join(A.lines({**runs, "onward": {}, "carried": {0: runs["carried"][0]}}))                                 # (no reading before both orders are there)


def test_fcgs_standard_rates_judges_ten_scenes_by_the_note_s_rules():
    """E095's block on made-up files: every question is read on them; the three scenes that development has seen change no verdict, every rule falls on the right side of its line, and what is missing
    is said."""
    from gsclab.analysis import fcgs_standard_rates as SR
    from gsclab.analysis.fcgs_combined_rates import MIDDLE, RATES
    from gsclab.analysis.fcgs_posterior_source import SEEDS, STREAMS

    names = {"still": "V", "learning": "V@l", "fresh": "V@f"}
    size = {sid: 1_000_000 + 400_000 * k for k, sid in enumerate(SR.SCENES)}
    fine = dict(zip(RATES, (1.6, 1.0, 0.7)))                        # (the bits of a rate, of the middle one's)
    each = {"fea": 10.0, "feq": 25.0, "geo": 40.0}                  # bits a Gaussian

    def files(cut: dict, seen: dict | None = None) -> dict:
        """{rate: {arm: {seed: {scene: record}}}}: `cut` in % of FM's; F0's is 5 % larger; the untaught head is there at the middle rate alone."""
        def of(k: int, sid: str, arm: str, seed: int) -> float:
            c = (seen if seen and sid in SR.SEEN else cut).get(arm, {"F0": -5.0}.get(arm, 0.0))
            return 1 - (c + (0.05 * (k % 3) + 0.02 * seed if arm in cut else 0.0)) / 100
        return {r: {a: {s: {sid: _made_up_file(n, fine[r] / 8, {x: b * of(k, sid, a, s) for x, b in each.items()}) for k, (sid, n) in enumerate(size.items())} for s in SEEDS}
                    for a in ("F0", "FM", *cut) if a != "fresh" or r == MIDDLE} for r in RATES}

    base = {r: {sid: {**{s: {"coded": 1.06 * b * n * fine[r]} for s, b in each.items()}, "side": {"xyz": 16.0 * n, "mask": 0.8 * n}} for sid, n in size.items()} for r in RATES}
    pictures = {sid: {r: {"psnr": 28.0 - 0.4 * i + 0.1 * k} for i, r in enumerate(RATES)} for k, sid in enumerate(SR.SCENES)}
    cut = {"still": 20.0, "learning": 20.8, "fresh": 20.2}
    got = {"files": files(cut), "read": {r: {} for r in RATES}, "base": base, "pictures": pictures}
    dl3dv = files({"learning": 25.0})
    held = files({"still": 20.0, "learning": 20.4})[MIDDLE]
    text = "\n".join(SR.lines(got, names, "learning", dl3dv, held))
    assert "BD-PSNR +" in text and "BD-rate −" in text
    assert "BD-rateを出せた10シーンだけでは" in text and "入れたシーン：なし。" in text and "F0の値が、入れ物だけの得" in text
    bent = {**got, "pictures": {sid: {r: {"psnr": v["psnr"] + (2.0 if sid == "truck" and r == MIDDLE else 0.0)} for r, v in p.items()} for sid, p in pictures.items()}}
    assert "BD-rateを出せた9シーンだけでは" in (more := "\n".join(SR.lines(bent, names, "learning", dl3dv, held))) and "入れたシーン：truck（PSNRがλの順に並ばない）。" in more and "3点が曲線にならないシーン：1）" in more
    assert text.count("**成り立つ**") == 4 and "読み：**持ち越す**" in text and "**種類の違うシーンでは、学び続ける得が大きい**" in text and "別の種類のシーンでも、ファイル全体がF0より小さい" in text
    # the three seen scenes: their numbers move the tables' last column only
    odd = {**got, "files": files(cut, {"still": -30.0, "learning": -40.0, "fresh": 60.0})}
    other = "\n".join(SR.lines(odd, names, "learning", dl3dv, held))
    rows = lambda t: [line.rsplit(" | ", 1)[0] for line in t.split("\n") if line.startswith(("| 1e-4", "| 4e-4", "| 16e-4"))]      # noqa: E731
    assert len(rows(text)) == 3 and rows(text) == rows(other) and text != other
    asked = lambda t: t[t.index("### H95-S"):t.index("### H95-B")]                                                                    # noqa: E731
    assert asked(text) == asked(other) and "fresh vs still" in asked(text) and "まだない" not in asked(text)
    # the saving is that of the files' main symbols, with what a file spends on them
    one, fm = (got["files"][MIDDLE][a][1]["room"]["ledger"] for a in ("learning", "FM"))
    main = lambda ledger: sum(ledger[k] for k in (*STREAMS, "apart", "ranges", "lanes"))                                             # noqa: E731
    assert abs(SR.RR.savings(got["files"][MIDDLE], "learning")[1]["room"] - 100 * (1 - main(one) / main(fm))) < 1e-9
    # the lines of H95-C and H95-A
    assert [SR.carried(v) for v in ([0.7, 0.9, 1.1], [0.66, 0.9, 1.0], [0.9, 0.3, 1.0])] == ["持ち越す", "一部だけ持ち越す", "持ち越さない"]
    a, b = SR.line_of([1e6, 2e6, 4e6], [1.0, 1.5, 2.0])
    left = SR.beyond({"x": 2.7, "y": 2.2}, {"x": 4e6, "y": 2e6}, (a, b))
    assert abs(b - 0.5) < 1e-9 and abs(left["x"] - 0.7) < 1e-9 and abs(left["y"] - 0.7) < 1e-9
    assert [SR.adapted({"mean": m, "se": 0.1}) for m in (0.3, 0.1, -0.3)] == ["種類の違うシーンでは、学び続ける得が大きい", "同じくらい", "小さい"]
    r = SR.ratio({"mean": 20.0, "se": 1.0}, {"mean": 25.0, "se": 0.5})
    assert abs(r["r"] - 0.8) < 1e-12 and abs(r["se"] - 0.8 * (0.05 ** 2 + 0.02 ** 2) ** 0.5) < 1e-12
    # what is not measured yet is said, and nothing is judged on one seed
    part = {**got, "files": {r: ({a: {0: v[0]} for a, v in got["files"][r].items()} if r == MIDDLE else {}) for r in RATES}, "pictures": None}
    assert "\n".join(SR.lines(part, names, "learning", {}, {})).count("- まだない。") == 4


def test_fcgs_base_bits_keeps_the_scenes_that_are_measured(tmp_path, monkeypatch):
    """FCGS's own bits on a named set: one scene at a time, kept as they are done, the names cut as asked for."""
    from gsclab import fcgs_base_bits as B

    plys = []
    for name in ("room", "train", "playroom", "truck"):
        p = tmp_path / "models" / name / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x" * 1000)
        plys.append(p)
    done = []
    record = lambda n: {**{s: {"ideal": 1.0, "rows": n, "coded": 8.0} for s in B.T.STREAMS}, "gaussians": n, "side": {"xyz": 4.0}}      # noqa: E731
    monkeypatch.setattr(B, "plys_of", lambda name: plys)
    monkeypatch.setattr(B.T, "trained", lambda cfg: (None, {}))
    monkeypatch.setattr(B.fb, "fcgs", lambda gpcc=False: None)
    monkeypatch.setattr(B.T, "evaluate", lambda model, extras, scenes, coded, side: done.append(B.T.scene_id(scenes[0])) or {B.T.scene_id(scenes[0]): record(len(done))})
    cfg = {"lam": 0.0004, "scene_set": "standard", "scene": "room,train", "data.model_path": str(tmp_path / "out")}
    (tmp_path / "out").mkdir()
    first = B.measure(cfg)
    assert done == ["room", "train"] and list(first["scenes"]) == done and first["scenes"]["train"]["side"] == {"xyz": 4.0}
    assert B.measure(cfg)["scenes"] == first["scenes"] and done == ["room", "train"]
    assert list(B.measure({**cfg, "scene": None})["scenes"]) == ["room", "train", "playroom", "truck"]


def test_thinned_scenes_keep_the_needed_rows_as_they_were(tmp_path, monkeypatch):
    """gsclab.thinned_scenes: the share with the largest need (or as many drawn by the scene's own generator) stays, byte for byte and in the file's order, in the dataset's folders; `<rule>:<set>` names
    the copies."""
    import json

    import numpy as np

    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_final as FN
    from gsclab import thinned_scenes as TS

    names = [*"xyz", "nx", "ny", "nz", *(f"f_dc_{i}" for i in range(3)), *(f"f_rest_{i}" for i in range(45)), "opacity", *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(41, 62)).astype("<f4")
    ply = tmp_path / "data" / "2K" / "abcd" / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    ply.parent.mkdir(parents=True)
    ply.write_bytes(("ply\nformat binary_little_endian 1.0\nelement vertex 41\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode() + rows.tobytes())
    need = rng.permutation(41).astype(float)
    need[need < 12] = 0.0                                                # (never seen: they go first)
    monkeypatch.setattr(TS, "FOLDER", tmp_path / "thinned")
    monkeypatch.setattr(TS, "needs", lambda xyz, fea, views: need)
    monkeypatch.setattr("gsclab.fcgs_render.views", lambda folder, split: ["a view"] if split == "train" else [])
    monkeypatch.delenv("GSCLAB_RAM_MARGIN", raising=False)
    out = TS.make(ply, ["top0.5", "top0.25", "random0.5"])
    assert {r: o["kept"] for r, o in out.items()} == {"top0.5": 21, "top0.25": 11, "random0.5": 21} and out["top0.5"]["never_seen"] == 12
    for rule in out:
        path = TS.path_of(rule, ply)
        assert path == tmp_path / "thinned" / rule / "2K" / "abcd" / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        _, some = TS.raw_rows(path)
        at = [int(np.flatnonzero((rows == r).all(1))[0]) for r in some]
        assert at == sorted(at) and len(some) == out[rule]["kept"]
        if rule.startswith("top"):
            assert set(at) == set(np.argsort(-need, kind="stable")[: len(at)])
        xyz, fea = fb.read_gaussians_cpu(path)
        whole = fb.read_gaussians_cpu(ply)
        assert (xyz.numpy() == whole[0].numpy()[at]).all() and (fea.numpy() == whole[1].numpy()[at]).all()
        assert json.loads(path.with_suffix(".json").read_text())["kept"] == len(at)
    assert (TS.kept("random0.5", need, "abcd") == TS.kept("random0.5", need * 2, "abcd")).all() and (TS.kept("random0.5", need, "abcd") != TS.kept("random0.5", need, "abce")).any()
    assert TS.make(ply, ["top0.5", "top0.25"]) == {}                     # (kept)
    monkeypatch.setattr(TS, "SETS", None)
    monkeypatch.setattr(FN, "plys_of", lambda name: [ply] if name == "official/5" else [])
    assert TS.plys_of("official/5") == [ply] and TS.plys_of("top0.25:official/5") == [TS.path_of("top0.25", ply)]
    with pytest.raises(AssertionError):
        TS.plys_of("best0.5:official/5")
    # the measurements' modules take the sets' names from here
    asked = []
    monkeypatch.setattr("gsclab.fcgs_base_bits.main", lambda argv: asked.append(argv) or 0)
    from gsclab import fcgs_base_bits as B
    from gsclab import fcgs_combined_train as CT

    monkeypatch.setattr(CT, "plys_of", CT.plys_of)
    monkeypatch.setattr(B, "plys_of", B.plys_of)
    assert TS.main(["a.yaml", "by=fcgs_base_bits", "scene_set=random0.5:official/5"]) == 0 and asked == [["a.yaml", "scene_set=random0.5:official/5"]]
    assert B.plys_of("random0.5:official/5") == [TS.path_of("random0.5", ply)] == FN.plys_of("random0.5:official/5") and CT.plys_of("official/5") == [ply]


def test_fcgs_thinned_rates_judge_the_share_of_the_gain_that_stays(tmp_path, monkeypatch):
    """E096's block on made-up files: the ratio of the thinned scenes' mean saving to the same whole scenes', its standard error by leaving scenes out, the note's lines, and nothing judged before both
    seeds are there."""
    import json

    from gsclab.analysis import fcgs_thinned_rates as TR
    from gsclab.analysis.fcgs_posterior_source import SEEDS

    ids = [f"s{k}" for k in range(20)]

    def files(cut: float, share: float, scenes: list = ids) -> dict:
        def rec(k: int, sid: str, arm: str, seed: int) -> dict:
            c = {"F0": -5.0, "FM": 0.0}.get(arm, cut * (1 + 0.01 * (k % 5)) + 0.02 * seed + 0.5 * (arm == "learning"))
            return _made_up_file(int((1_000_000 + 50_000 * k) * share), 1.0, {s: b * (1 - c / 100) for s, b in (("fea", 10.0), ("feq", 25.0), ("geo", 40.0))})
        return {a: {s: {sid: rec(k, sid, a, s) for k, sid in enumerate(scenes)} for s in SEEDS} for a in ("F0", "FM", "still", "learning")}

    pictures = {sid: {"uncompressed": {"psnr": 28.0}, TR.MIDDLE: {"psnr": 27.9}} for sid in ids}
    got = {"thin": {r: files(c, 0.5) for r, c in (("top0.5", 17.0), ("top0.25", 12.0), ("random0.5", 18.0))}, "read": {r: {} for r in TR.RULES}, "pictures": {r: pictures for r in TR.RULES},
           "full": files(20.0, 1.0), "full_pictures": pictures}
    names = {"still": "V", "learning": "V@l"}
    text = "\n".join(TR.lines(got, names, "still"))
    assert text.count("**成り立つ**") == 3 and "k = 0.850 ± 0.000" in text and "k = 0.600 ± 0.000" in text and "読み：**一部だけ残る**" in text and "対照 − 重みの大きい1/2）：+1.0" in text, text
    assert text.count("| 27.900 |") == 4 and "- まだない。" not in text
    assert [TR.reading(v) for v in ([0.7, 0.67], [0.9, 0.5], [0.9, 0.3])] == ["疎なシーンでも残る", "一部だけ残る", "残らない"]
    k = TR.kept({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 2.0, "b": 2.0, "c": 4.0})
    left = [5 / 6, 4 / 6, 3 / 4]
    assert abs(k["k"] - 0.75) < 1e-12 and abs(k["se"] - (2 / 3 * sum((v - sum(left) / 3) ** 2 for v in left)) ** 0.5) < 1e-12
    part = {**got, "thin": {r: {a: {0: per[0]} for a, per in v.items()} for r, v in got["thin"].items()}}
    assert "\n".join(TR.lines(part, names, "still")).count("- まだない。") == 3
    # from the folders: of the whole scenes' files only those that were thinned, and what another process read
    def put(folder, runs: dict, mode: str = "encode") -> None:
        for a, per in runs.items():
            for s, scenes in per.items():
                path = folder / f"lmb{TR.MIDDLE}" / (a if a == "F0" else f"{a}_seed{s}") / mode / "results.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"fcgs": {"scenes": scenes}}))
    for r in TR.RULES:
        put(tmp_path / "E096" / "files" / r, got["thin"][r])
    put(tmp_path / "E096" / "files" / "top0.5", {"still": {0: {"s0": {"all_equal": True, "fcgs_equal": True}}}}, "decode")
    put(tmp_path / "E094" / "rapid", files(20.0, 1.0, [*ids, "another"]))
    read = TR.load(tmp_path / "E096", tmp_path / "E094")
    assert read["thin"] == got["thin"] and set(read["full"]["still"][1]) == set(ids) and read["full"] == got["full"]
    assert "k = 0.850 ± 0.000" in "\n".join(TR.lines({**read, "pictures": got["pictures"], "full_pictures": pictures}, names, "still"))
    assert "| 重みの大きい1/2 | 学ばない頭（`still`） | 0 | 1/20 | 1 | 1 |" in "\n".join(TR.read_back(read))


def test_family_tree_says_when_two_lines_parted():
    import numpy as np
    import torch

    from gsclab.family_tree import CLONE, SPLIT, Family, parted, roots

    g, family = np.random.default_rng(3), Family(7)
    alive = list(range(7))
    lines = {k: [(k, 0)] for k in range(7)}                              # each individual's ancestors with the step at which it left the one before
    for step in range(100, 1500, 100):
        rows = np.flatnonzero(g.random(len(alive)) < 0.4)
        clones, splits = rows[::2], rows[1::2]
        for picked, copies, kind in ((clones, 1, CLONE), (splits, 2, SPLIT)):
            parents = np.tile(family.who.numpy()[picked], copies)
            first = family.total
            family.born(torch.from_numpy(parents), step, kind)
            for i, q in enumerate(parents):
                lines[first + i] = [*lines[int(q)], (first + i, step)]
        mask = torch.zeros(len(family.who), dtype=torch.bool)
        mask[torch.from_numpy(splits)] = True                            # a split ends the one it is made of
        mask |= torch.from_numpy(g.random(len(mask)) < 0.05)
        family.gone(mask)
        alive = family.who.tolist()
    t = family.table()
    assert len(alive) > 30 and (np.diff(t["birth"]) >= 0).all() and len(t["parent"]) == family.total
    assert [lines[k][0][0] for k in range(family.total)] == roots(t["parent"]).tolist()

    def walked(a, b):
        if a == b:
            return np.iinfo(np.int64).max
        same = 0
        for x, y in zip(lines[a], lines[b]):
            if x[0] != y[0]:
                break
            same += 1
        rest = [line[same][1] for line in (lines[a], lines[b]) if len(line) > same]
        return min(rest) if same else -1

    a, b = (x.ravel() for x in np.meshgrid(alive, alive))
    assert parted(t["parent"], t["birth"], a, b).tolist() == [walked(int(x), int(y)) for x, y in zip(a, b)]
    assert parted(t["parent"], t["birth"], a.reshape(len(alive), -1), b.reshape(len(alive), -1)).shape == (len(alive), len(alive))


def test_family_tree_starts_from_a_model_s_positions(tmp_path):
    """The training without copies begins at the positions of a model's .ply, bit for bit, whatever else its rows hold; its families are single Gaussians."""
    import numpy as np
    import torch
    from plyfile import PlyData, PlyElement

    from gsclab.family_tree import Family, positions_of, roots

    want = np.random.default_rng(5).normal(size=(50, 3)).astype(np.float32)
    rows = np.zeros(50, dtype=[(c, "<f4") for c in ("x", "y", "z", "nx", "opacity")])
    for i, c in enumerate("xyz"):
        rows[c] = want[:, i]
    rows["opacity"] = 7
    PlyData([PlyElement.describe(rows, "vertex")]).write(str(tmp_path / "a.ply"))
    got = positions_of(tmp_path / "a.ply")
    assert got.dtype == np.float32 and np.array_equal(got, want)
    family = Family(len(got))
    family.gone(torch.zeros(len(got), dtype=torch.bool))
    table = family.table()
    assert np.array_equal(roots(table["parent"])[table["who"]], np.arange(50))


def test_family_rows_leave_out_relatives_or_as_many_others():
    from types import SimpleNamespace

    import numpy as np
    import torch

    from gsclab import family_rows as FR
    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_scene_memory as SM

    g = np.random.default_rng(5)
    kin = g.random((300, FR.WIDE)) < g.random((300, 1))
    gone = FR.pairs(kin[:, :64], np.random.default_rng(1))
    for a, b in FR.RANKS:                                                # the rarer kind goes and as many of the other: the same number of either in every range of ranks
        some = np.minimum(kin[:, a:b].sum(1), (~kin[:, a:b]).sum(1))
        assert (gone[0][:, a:b].sum(1) == some).all() and (gone[1][:, a:b].sum(1) == some).all()
    assert not (gone[0] & ~kin[:, :64]).any() and not (gone[1] & kin[:, :64]).any()
    one = np.zeros((1, 64), bool)
    one[0, [9, 40]] = True                                               # (a lone relative: its neighbour by rank goes in the other memory)
    assert all(abs(np.flatnonzero(FR.pairs(one, np.random.default_rng(k))[1][0]) - [9, 40]).tolist() == [1, 1] for k in range(5))
    assert FR.first(np.array([[False, True, True, False, True], [False, False, False, True, False]]), 2).tolist() == [[1, 2], [0, 3]]
    picks = np.sort(np.array([g.choice(200, 64, replace=False) for _ in range(200)]), 1)                # `around`: places next to those given, none twice, inside the look, and the same ones where there is no room
    drawn = np.stack([FR.around(picks, 210, np.random.default_rng(k)) for k in range(50)])
    assert (np.diff(drawn, axis=-1) > 0).all() and drawn.min() >= 0 and drawn.max() < 210 and abs((drawn - picks).mean()) < 0.1 and (drawn != picks).mean() > 0.3
    assert (FR.around(np.arange(64)[None], 64, g) == np.arange(64)).all()

    # a part of 6,000 rows of 5 to 40 families that live apart, one of them larger than the first look reaches, behind an earlier part of 3,000
    n, before, cum = 6000, 3000, [0, 900, 2000, 4000, 6000]
    size = np.array([4000, *g.integers(20, 400, 24)])
    root = g.choice(len(size), n + before, p=size / size.sum())
    xyz = torch.from_numpy(root[:, None] % 5 * 0.2 + 0.1 * g.random((n + before, 3)))
    parent = np.concatenate([np.full(len(size), -1), np.arange(len(size)), np.arange(len(size), 2 * len(size))[root]])       # a point, its clone, and every row a copy of that clone
    birth = np.concatenate([np.zeros(len(size)), np.full(len(size), 100), np.arange(n + before) // 10 + 200]).astype(np.int32)
    who = 2 * len(size) + np.arange(n + before)
    kinship = FR.Kinship({"who": who, "parent": parent, "birth": birth})
    for rows in (slice(n, n + before), slice(0, n)):
        m = np.arange(rows.stop - rows.start) % 3 == 0
        kinship.add(who[rows], {"mask_fea": torch.from_numpy(m), "mask_feq": torch.from_numpy(~m)})
    view = SM.BankView(xyz[n:].numpy(), torch.zeros(before, 8, dtype=torch.int16))
    places, reach = SimpleNamespace(xyz=xyz[:n], sel=None), {"bank": True, "grow": 0.125, "chunk": 512, "real": False}
    rows = np.sort(g.choice(n, 700, replace=False))
    plain = SE.positions(SE.Reach("geo", **reach), places, cum, view)
    FR.POSITIONS = SE.positions
    found = {m: FR.positions(FR.Kin("geo", m, kinship, **reach), places, cum, view).near(rows) for m in FR.MEMORIES}
    want, seen = plain.near(rows), kinship.seen["geo"]
    assert found["all"]["valid"].all() and all(np.array_equal(found["all"][k], want[k]) for k in ("i", "gap", "bank", "stage", "valid")) and np.allclose(found["all"]["d2"], want["d2"])
    assert np.allclose(plain.offsets(rows, want), FR.positions(FR.Kin("geo", "all", kinship, **reach), places, cum, view).offsets(rows, found["all"]))
    at = lambda f: np.where(f["bank"], n + f["i"], f["i"])               # noqa: E731
    starts = plain.pos.starts[plain.pos.sub_stages(rows)]
    left = (root[at(found["no_kin"])] == root[rows][:, None]).any(1)     # (64 others were not found: only where the part has some rows before the row's sub-stage, but fewer than the wider look asks for)
    assert np.array_equal(seen["short"], left) and set(starts[left]) == {512, 900} and (seen["kin"].sum(1) > FR.WIDE - 64)[~left].any()
    far, mixed = (np.sqrt(found[m]["d2"][~left]).mean(1) for m in ("no_kin", "as_far"))                  # as far away as the others, but with relatives among them, and nobody twice
    mates = (root[at(found["as_far"])] == root[rows][:, None]).sum(1)
    assert abs(mixed.mean() / far.mean() - 1) < 0.02 and mates[~left].mean() > 5 and all(len(set(row)) == 64 for row in at(found["as_far"]).tolist())
    assert set(seen["looks"]) == set(FR.MEMORIES) and np.array_equal(seen["looks"]["as_far"][:, 1], mates) and np.allclose(seen["looks"]["no_kin"][~left, 0], far) and not seen["looks"]["no_kin"][~left, 1].any()
    for k, r in enumerate(rows):
        old = np.concatenate([np.arange(starts[k]), np.arange(n, n + before)])
        others = old[root[old] != root[r]]
        d2 = ((xyz[others] - xyz[r]) ** 2).sum(-1).numpy()
        assert left[k] or np.allclose(np.sort(d2)[:64], found["no_kin"]["d2"][k])
        mine, relatives = at(want)[k], root[at(want)[k]] == root[r]
        assert np.array_equal(seen["since"][k] >= 0, relatives) and (seen["since"][k][relatives] == np.minimum(birth[who[mine[relatives]]], birth[who[r]])).all()
        for m, kind in (("fewer_kin", relatives), ("fewer_others", ~relatives)):
            gone = seen["gone"][m][k]
            stay = 64 - gone.sum()
            assert kind[gone].all() and np.array_equal(at(found[m])[k][:stay], mine[~gone]) and (np.diff(found[m]["d2"][k]) >= 0).all()
        assert seen["gone"]["fewer_kin"][k].sum() == seen["gone"]["fewer_others"][k].sum()
        near = old[np.argsort(((xyz[old] - xyz[r]) ** 2).sum(-1).numpy(), kind="stable")]
        look = 256 if (root[near[:256]] == root[r]).sum() >= 64 or 0 < starts[k] < 1024 else 1024
        mates = near[:look][root[near[:look]] == root[r]][:64]
        fill = [i for i in near if root[i] != root[r]][: 64 - len(mates)]
        assert set(at(found["only_kin"])[k]) == {*mates, *fill} and (np.diff(found["only_kin"]["d2"][k]) >= 0).all()


def test_family_kin_tells_relatives_from_near_rows():
    """E097's block on made-up rows: the relatives' share by rank and time, their weight beside other candidates' of the same ranks, how well the pair of memories is matched, and the two readings."""
    import numpy as np
    import torch

    from gsclab.analysis import family_kin as FK
    from gsclab.analysis.fcgs_posterior_source import STREAMS

    g, n = np.random.default_rng(1), 500
    since = np.where(g.random((n, 64)) < 0.3, g.choice([900, 7000], (n, 64)), -1).astype(np.int16)
    since[:20] = -2                                                      # (rows without candidates: they count nowhere)
    rank = 1.0 / (1 + np.arange(64))
    w = rank * np.where(since == 900, 1.5, np.where(since == 7000, 3.0, 1.0))
    gone = {}
    for k, name in enumerate(("fewer_kin", "fewer_others")):
        drop = np.zeros((n, 64), bool)
        drop[:, 2 + k] = True
        gone[name] = torch.from_numpy(np.packbits(drop, axis=1))
    part = {s: {"since": torch.from_numpy(since), "weights": torch.from_numpy(w).half(), "far": torch.ones(n, 64), "d2": torch.from_numpy(np.arange(1, 65, dtype=np.float32) ** 2).expand(n, 64), "gone": gone}
            for s in STREAMS}
    kin = since[20:] >= 0
    got = FK.shares([part], "geo")
    assert abs(got["kin"] - kin.mean()) < 1e-9 and np.allclose(got["ranks"], [kin[:, a:b].mean() for a, b in FK.RANKS]) and abs(sum(got["times"]) - 1) < 1e-9 and got["times"][1] == 0
    whole, early, *_, later = [FK.beside([part], "geo", "weights")[k] for k in (0, 1, 2, 4)]
    assert 1.4 < early[0] < 1.6 and 2.7 < later[0] < 3.3 and early[0] < whole[0] < later[0]
    assert all(abs(r - 1) < 1e-9 for r, c in FK.beside([part], "geo", "far") if c) and FK.beside([part], "geo", "far")[2][1] == 0
    pair = FK.matched([part], "feq")
    assert pair["gone"] == 1 and abs(pair["distance"] - 3 / 4) < 1e-9
    assert len(FK.described([part])) == 17

    def run(more: float, stays: float) -> dict:
        return {f"s{k}": {at: {"all": 20.0 + k, "no_kin": 5 + stays * (15.0 + k), "only_kin": 21.0, "fewer_others": 18.0 + k + more + 0.01 * k, "fewer_kin": 18.0 + k, "none": 5.0} for at in ("main", *STREAMS)}
                for k in range(10)}

    text = "\n".join(FK.verdict_lines({0: run(1.0, 0.9), 1: run(0.8, 0.9)}))
    assert "**成り立つ**" in text and "k = 0.900" in text and "近さだけで、ほぼ足りる" in text and "+0.945" in text
    text = "\n".join(FK.verdict_lines({0: run(1.0, 0.4), 1: run(-0.2, 0.4)}))
    assert "**成り立たない**" in text and "親戚が、得の大部分を持つ" in text
    assert "まだない" in FK.verdict_lines({0: run(1.0, 0.4)})[0] and len(FK.table({0: run(1, 0.5)})) == 9

    # beside the registered numbers: k's interval over the scenes, what is lost by distance and what by kinship, and the pair where the distances are equal
    two = {0: run(1.0, 0.4), 1: run(0.8, 0.4)}
    low, high = FK.interval(two)
    assert low < FK.share_kept(two[0]) < high and high - low < 0.05 and "をまたぐ" not in "".join(FK.by_stream(two)) and len(FK.by_stream(two)) == 7
    far = {s: {i: {at: {**v, "as_far": v["no_kin"] + 3.0} for at, v in got.items()} for i, got in x.items()} for s, x in two.items()}
    bits = {s: {i: {"fea": 1.0, "feq": 3.0, "geo": 4.0, "main": 8.0} for i in x} for s, x in far.items()}
    assert "| ・同じ遠さで、親戚がいなくなって失う分 | +3.00 | +0.38 | +1.12 | +1.50 |" in FK.where_it_goes(far, bits) and len(FK.where_it_goes(two, bits)) == 6
    one = {**part["geo"], "short": torch.from_numpy(np.arange(n) % 10 == 3), "part_rows": 9000}
    one["d2"] = one["d2"].clone()
    one["d2"][: n // 2, 3] = one["d2"][: n // 2, 2] * 1.0201 ** 2 * 0.998                                     # (in half of the rows the two that go are as far away)
    one["bits"] = {"fm": torch.full((n,), 10.0), **{m: torch.full((n,), 8.0) for m in FK.MEASURED}}
    one["bits"]["fewer_kin"] = torch.where(torch.arange(n) < n // 2, 8.5, 9.0)
    parts = [{s: one for s in STREAMS}]
    assert abs(FK.totals(parts)["main"]["fm"] - 3 * 9000 * 10) < 1e-6
    got = FK.equal_rows(parts)
    assert abs(got["gone"]["geo"][0] - 7.5) < 1e-6 and abs(got["equal"]["main"][0] - 5.0) < 1e-6 and got["gone"]["feq"][1] == 1 and abs(got["equal"]["feq"][1] - 0.5) < 1e-9
    near = FK.neighbours(parts, "fea")
    assert 3 < near["pairs"] < 5 and near["far"] == 1 and near["weights"] > 1 and abs(near["d"] - 1) < 0.03
    assert "数に入れなかった行（`short`）：fea 50/500" in "\n".join(FK.sensitivity(parts))


def test_fcgs_times_block_reads_the_clock_by_the_registered_rule():
    """E098's block on made-up times: the ratios, the line at ten times FCGS's decoding, the card's speed that makes a run count, and what a single scene pays."""
    from gsclab.analysis import fcgs_times as FT

    def got(per_million: float, speed=(10.0, 9.5)) -> dict:
        main = {"fea": 0.1, "feq": 0.3, "geo": 0.4}
        one = lambda n, more: {"encode": 2 * per_million * n / 1e6 + more, "decode": per_million * n / 1e6 + more, "exact": True, "bytes": n, "encode_gib": [2.0, 3.0], "decode_gib": [1.5, 2.5],  # noqa: E731
                               "ledger": {"xyz": 0.15 * n, "mask": 0.05 * n, **{s: v * n * (1 - per_million / 1000) for s, v in main.items()}, "header": 0.8 * n * per_million / 1000, "total": n},
                               "steps": {k: {s: per_million * n / 1e6 / 3 for s in main} for k in ("encode", "decode")}}
        return {"speed": list(speed), "load_seconds": 5.0, "main_memory_gib": 3.0, "scenes": {k: {"gaussians": n, "rounds": [one(n, 7.0), one(n, 0.0)]} for k, n in (("a", 500_000), ("b", 1_500_000))}}

    per = {"fcgs": got(6), "fm": got(7), "still": got(48), "learning": got(144)}
    text = FT.block(per)
    assert "**8.0倍**" in text and "`still`の3.0倍" in text and "頭はこのままにして" in text and "8割以上" in text and "still 9.5〜10.0" in text
    assert "| FCGS（公式のコード） | 6.0／3.0 | 18.0／9.0 | 12.0／6.0 | 2.00／1.50 |" in text
    assert "still 55.0／31.0秒（2回目は48.0／24.0秒" in text
    per["still"], per["fm"] = got(61), got(7, speed=(10.0, 7.9, 9.9))        # (slow after one of the rounds only)
    text = FT.block(per)
    assert "**10.2倍**" in text and "軽い頭の実験を" in text and "**fmは8割を下回ったので、測り直す。**" in text
    per["fcgs"]["scenes"]["a"]["rounds"][0]["exact"] = False
    assert "**fcgsで1回、書いたものと違う値が戻った**" in FT.block(per) and "まだない（learningが残っている）" in FT.block({k: per[k] for k in ("fcgs", "fm", "still")})
    assert "どの回も一致した" in text and "| geo | still | 40.7 | 0.751 | 0.043 | 1.2 |" in text and "| feq | fm | 4.7 | 0.596 | — | — |" in text       # (2 M Gaussians: 48.8 kB less for 36 s more)
    assert "| `learning`（学び続ける頭） | 2.000 | 0.400 | 1.370 | 0.2304 | +0.00% |" in text and "作業の種類ごと" not in text
    per["still"]["split"] = {"scene": "a", "split": {"encode": {"coder": 1.0, "rest": 3.0}, "decode": {"channels": 2.0, "rest": 0.0}}}
    per["no_regression"] = FT.cut({"x": got(30)}, {"a"})["x"]            # (an arm beside the note's four, timed on one scene)
    text = FT.block(per)
    assert "| E092の、回帰（L）なし | 30.0／15.0 | 60.0／30.0 |" in text and "| feq | no_regression | 5.0 |" in text and "**10.2倍**" in text
    first, last = text.split("部品を外した頭")
    assert "no_regression" not in first.split("復号の一致")[1] and "| `still`（学びを足さない頭） | 61.0／30.5 | 122.0／61.0 |" in last and "1シーンの合計" in last and "| geo | still | 10.2 |" in last
    assert "| 確率の表と算術符号 | 25% | 0% |" in text and "| 頭の、チャネルごとの計算 | 0% | 100% |" in text
    text = FT.block(per, capped=got(4), first={"fm": got(9, speed=(10.0, 6.0))})       # (FCGS once more, faster with less memory reserved; FM's times before it was timed again)
    assert "**15.2倍**" in text and "そのまま12.0秒、確保するメモリを22 GiBまでに抑えて8.0秒" in text and "倍率：15.2・15.2" in text and "| FCGS（同じコード、確保するメモリを22 GiBまでに抑えて） | 4.0／2.0 |" in text
    assert "fmの、測り直す前の値（2.00 M個の合計）：符号化36.0秒、復号18.0秒（カードの速さは6.0〜10.0 TFLOP/s）。測り直した値は28.0秒と14.0秒。" in text
    assert "**10.2倍**" in FT.block(per, capped=got(8))                  # (the slower one does not count)


def test_fcgs_rapid_times_block_reads_by_the_registered_rules(tmp_path):
    """E101's block on made-up times: when the time counts (every round exact, also in another process; the bytes those of the quick codec; the card fast), the three readings of the ratio."""
    import json

    from gsclab.analysis import fcgs_rapid_times as RT

    def got(per_million: float, main: float = 1.0, more: dict | None = None, exact: bool = True, speed=(26.0, 25.0)) -> dict:
        def one(n: int) -> dict:
            ledger = {"xyz": 2 * n, "fea": round(main * n), "feq": round(3 * main * n), "geo": round(5 * main * n), **(more or {"still": n, "header": 40})}
            return {"encode": 2 * per_million * n / 1e6, "decode": per_million * n / 1e6, "exact": exact, "bytes": sum(ledger.values()), "encode_gib": [2.0, 3.0], "decode_gib": [1.5, 2.5], "ledger": ledger}
        return {"speed": list(speed), "load_seconds": 9.0, "main_memory_gib": 3.0, "scenes": {k: {"gaussians": n, "rounds": [one(n), one(n)]} for k, n in (("a", 500_000), ("b", 1_500_000))}}

    old, new = {"fcgs": got(20), "fm": got(17), "still": got(120)}, lambda **k: got(k.pop("rate", 4), k.pop("main", 0.999), {"still": 7, "lanes": 4096}, **k)
    text = RT.block(new(), old, got(10), {"same": True})
    assert "4回のうち4回で" in text and "**正しい。**" in text and "**-0.10%**" in text and "線の内側" in text and "8.0秒で、FCGS（速いほうの測り、20.0秒）の**0.40倍**（シーンごとに0.40・0.40）" in text
    assert "`still`の30分の1 → **同じカードで、FCGSの公開のコードより遅くならない。頭はこのままにする。**" in text and "| `still`と同じ頭、専用のカーネル（E101） | 4.0／2.0 | 12.0／6.0 | 8.0／4.0 |" in text
    assert "**FCGSの3.0倍。頭はこのままにする。**" in RT.block(new(rate=30), old, got(10), {"same": True}) and "**軽い頭の実験を登録する。**" in RT.block(new(rate=101), old, got(10), {"same": True})
    for more in (dict(capped=None), dict(other=None), dict(other={"same": False}), dict(rapid=new(main=0.99)), dict(rapid=new(main=1.002)), dict(rapid=new(exact=False)), dict(rapid=new(speed=(26.0, 20.0)))):
        assert "**まだ数えない。**" in RT.block(**{**dict(rapid=new(), old=old, capped=got(10), other={"same": True}), **more}), more
    more = RT.block(new(), {**old, "learning": got(200)}, got(10), {"same": True}, new(rate=12))
    assert "`rapid_learning`、記述）：4回のうち4回で" in more and "復号の合計は24.0秒で、FCGSの1.2倍、E098の`learning`（400秒）の17分の1。主な記号の合計は、それに対して-0.10%。" in more
    (tmp_path / "times" / "rapid").mkdir(parents=True)
    (tmp_path / "times" / "rapid" / "results.json").write_text(json.dumps({"times": got(4, more={"apart": 5, "lanes": 4096})}))
    assert RT.load(tmp_path / "none") is None and RT.load(tmp_path)["scenes"]["a"]["rounds"][0]["ledger"]["still"] == 5 and RT.apart(tmp_path) is None
    (tmp_path / "apart").mkdir()
    for name, digests in (("scene.bin.json", [{"decoder": {"xyz": "1"}, "fcgs": {"xyz": "1"}}]), ("read.pt.json", [{"xyz": "1"}])):
        (tmp_path / "apart" / name).write_text(json.dumps({"bytes": 9, "digests": digests}))
    assert RT.apart(tmp_path) == {"bytes": 9, "same": True}
    (tmp_path / "apart" / "read.pt.json").write_text(json.dumps({"bytes": 9, "digests": [{"xyz": "2"}]}))
    assert not RT.apart(tmp_path)["same"]


def test_fcgs_rapid_rates_block_on_made_up_files(tmp_path, monkeypatch):
    """E094's block on files of one codec: the main symbols with what a file spends on them, the whole file against F0's of the same kind and against FCGS's own, the learning's part, the reading back."""
    import json

    from gsclab.analysis import fcgs_rapid_rates as RR

    monkeypatch.setattr(RR, "ways", lambda: {"judged": "learning", "arms": {"still": "a", "learning": "b"}})
    ids, level = [f"s{i}" for i in range(6)], {"0.0001": 16, "0.0004": 12, "0.0016": 8}

    def rec(k: int, r: str, main: float) -> dict:
        one = 10_000 * (k + 1) * level[r]
        ledger = {"header": 40, "lengths": 9, "xyz": one, "sides": 30, "mask": 500, "fea_hyp": 50, "feq_hyp": 50, "geo_hyp": 50, "fea": round(one * main), "feq": round(2 * one * main), "geo": round(3 * one * main),
                  "apart": 7, "ranges": 800, "lanes": 4096}
        return {"bytes": sum(ledger.values()), "ledger": {"total": sum(ledger.values()), **ledger}}

    share = {"F0": 1.0, "FM": 0.95, "still": 0.72, "learning": 0.713}
    for r in RR.RATES:
        for arm, main in share.items():
            for s in (0, 1):
                folder = tmp_path / f"lmb{r}" / (arm if arm == "F0" else f"{arm}_seed{s}")
                for mode, scenes in (("encode", {sid: rec(k, r, main + 0.001 * s * (arm != "F0")) for k, sid in enumerate(ids)}), ("decode", {sid: {"all_equal": True, "fcgs_equal": sid != "s3"} for sid in ids[:4]})):
                    (folder / mode).mkdir(parents=True, exist_ok=True)
                    (folder / mode / "results.json").write_text(json.dumps({"fcgs": {"scenes": scenes}}))
    rates = {r: RR.load(r, tmp_path) for r in RR.RATES}
    text = "\n".join(RR.asked(rates, set(ids), "learning"))
    assert text.count("**成り立つ**") == 3 and "**ほぼ同じ**" in text and "学ばない同じ頭に対する" in text
    one, base = (sum(rec(2, "0.0004", main)["ledger"][k] for k in RR.MAIN) for main in (0.714, 0.951))
    assert abs(RR.savings(rates["0.0004"], "learning")[1]["s2"] - 100 * (1 - one / base)) < 1e-9
    pictures = {sid: {r: {"psnr": q + 0.01 * k, "ssim": 0.9, "lpips": 0.1} for r, q in zip(RR.RATES, (30.0, 29.8, 29.4))} for k, sid in enumerate(ids)}
    own = {r: {sid: 1.01 * rec(k, r, 1.0)["bytes"] for k, sid in enumerate(ids)} for r in RR.RATES}
    text = "\n".join(RR.files(rates, own, pictures, "learning"))
    assert "**LocoMocoが同じ100シーンで報告する値を超える**" in text and text.count("−0.99 ± 0.00") == 3 and "3点が曲線にならないシーン：0" in text, text
    assert "まだない" in "\n".join(RR.asked({**rates, "0.0001": {}, "0.0004": {}, "0.0016": {}}, set(ids), "learning")) and "そろってから" in "\n".join(RR.files(rates, own, None, "learning"))
    text = "\n".join(RR.read_back(rates, {r: RR.load(r, tmp_path, "decode") for r in RR.RATES}))
    assert text.count("| 4/6 | 4 | 3 |") == 3 * 7


def test_fcgs_times_rounds_of_the_scenes_of_e098():
    """Two rounds of the two smaller scenes and one of the largest, by the config itself; a codec that no scene has set up yet gets two."""
    import pytest
    import yaml

    from gsclab import fcgs_times as T
    from gsclab.paths import ROOT

    cfg = yaml.safe_load((ROOT / "configs/fcgs/e098.yaml").read_text())
    assert [T.rounds_of(cfg, s, k == 0) for k, s in enumerate(cfg["scenes"])] == [2, 2, 1] and T.rounds_of({"rounds": 2}, "a", True) == 2
    with pytest.raises(AssertionError, match="sets the codec up"):
        T.rounds_of(cfg, cfg["scenes"][2], True)


def test_fcgs_times_counts_the_processes_that_have_the_card_open_but_not_its_own(tmp_path):
    """gsclab.fcgs_times.others: a process that this one started (torch.compile's workers) may have the card open, one of another origin may not."""
    import os
    import signal
    import subprocess

    from gsclab import fcgs_times as T

    card = tmp_path / "nvidia0"                                          # (what the check looks for in the names of the open files)
    card.write_text("")
    with card.open() as f:
        own = subprocess.Popen(["sleep", "60"], stdin=f)
    stranger = int(subprocess.run(["bash", "-c", f"sleep 60 < {card} > /dev/null 2>&1 & echo $!"], capture_output=True, text=True, check=True).stdout)        # (its parent is gone at once)
    try:
        found = T.others()
        assert own.pid not in found and stranger in found, (own.pid, stranger, found)
        assert T._above(own.pid)[:2] == [own.pid, os.getpid()] and os.getpid() not in T._above(stranger)
    finally:
        own.kill()
        own.wait()
        os.kill(stranger, signal.SIGKILL)


def test_fcgs_times_split_counts_every_kind_of_work_once(monkeypatch):
    """gsclab.fcgs_times.Split on toy pieces: a piece that calls another one counts alone, the rest is what is left, and everything is as before afterwards."""
    import time
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_times as T

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    nap = lambda s: time.sleep(s)                                        # noqa: E731

    class Search:
        def __init__(self):
            nap(0.01)

        def get(self):
            nap(0.02)

    class Grids:
        def build(self):
            nap(0.01)

    class Toy:
        def __getattr__(self, name):
            if name.startswith("__") or name in ("end_file", "follow"):
                raise AttributeError(name)
            return lambda *a: nap(0.01)

    class Side(Toy):
        def block(self, steps):
            steps.table()

    class Arm:
        def __init__(self):
            self.steps, self.readers = {s: Toy() for s in T.C.STREAMS}, {s: Toy() for s in T.C.STREAMS}
            self.readers["geo"].__dict__["follow"] = lambda: nap(0.03)
            self.writing, self.reading = Side(), Side()

        def features(self):
            self._still()

        def _still(self):
            nap(0.02)

    way = SimpleNamespace(arm=Arm(), Q=SimpleNamespace(OnCard=Search, LeanGrids=Grids))
    before = Search.get, Search.__init__, Grids.build, T.C._contexts, T.C.decode_positions
    with T.Split(way) as split:
        t0 = time.time()
        Search().get()
        way.arm.features()                                               # (what it calls is the coder's kind, but counts as FM's here)
        way.arm._still()
        way.arm.steps["fea"].net()
        way.arm.reading.block(way.arm.steps["feq"])
        way.arm.readers["geo"].follow()
        nap(0.02)
        got = split.of(time.time() - t0)
    want = {"search": 0.03, "FM": 0.02, "coder": 0.03, "channels": 0.01, "learning": 0.03, "rest": 0.02}
    assert set(got) == set(want) and all(want[k] <= got[k] + 1e-3 < want[k] + 0.02 for k in want), got
    assert before == (Search.get, Search.__init__, Grids.build, T.C._contexts, T.C.decode_positions) and "features" not in vars(way.arm) and "net" not in vars(way.arm.steps["fea"])
    assert T.added([{"xyz": 1.0, "fea": 2.0}, {"xyz": 0.5, "geo": 1.0}]) == {"xyz": 1.5, "fea": 2.0, "geo": 1.0}


def test_fcgs_compact_parts_come_back_equal():
    """A parked part put away in whole steps (gsclab.fcgs_compact) gives every entry back, also through fcgs_lean.stream_view; what is no whole number of steps stays as it was."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from gsclab import fcgs_lean as lean
    from gsclab import fcgs_scene_errors as SE
    from gsclab import fcgs_scene_memory as SM
    from gsclab.fcgs_compact import Bank, Compact, bank_view, stream_view, whole

    g, n = torch.Generator().manual_seed(0), 60_000                                               # (every table is beyond LEAST)
    mask = torch.rand(n, generator=g) < 0.55
    fea, feq = int(mask.sum()), int((~mask).sum())
    model = SimpleNamespace(Q=1, freq_enc=lambda x: torch.cat([x, *(f(x * 2.0 ** k) for k in range(4) for f in (torch.sin, torch.cos))], -1))
    xyz, lat = torch.rand(n, 3, generator=g), torch.zeros(fea, 256)
    lat[:, 3:19] = torch.round(30 * torch.randn(fea, 16, generator=g)).clamp(-120, 120)
    q_fe, q_geo = torch.tensor([[0.0313]]).repeat(feq, 48), torch.tensor([[0.1, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01]]).repeat(n, 1)
    colours = torch.round(200 * torch.randn(feq, 48, generator=g)) * q_fe                          # (beyond int8)
    final = torch.zeros(n, 48)
    final[mask], final[~mask] = torch.randn(fea, 48, generator=g), colours
    part = {"n": n, "norm_xyz": xyz, "mask_fea": mask, "mask_feq": ~mask, "determ": True, "lat_q": lat, "lat_hyp_q": torch.round(3 * torch.randn(fea, 64, generator=g)), "fe_q": colours,
            "fe_hyp_q": torch.round(3 * torch.randn(feq, 16, generator=g)), "geo_q": torch.round(50 * torch.randn(n, 8, generator=g)) * q_geo, "geo_hyp_q": torch.round(torch.randn(n, 16, generator=g)),
            "q_fe": q_fe, "q_geo": q_geo, "fe_final": final, "freq": model.freq_enc(xyz), "sn": [0, 10000, 20000, 40000, n]}

    def same(a, b) -> bool:
        return (torch.equal(a, b) and (a.dtype != torch.float32 or torch.equal(torch.signbit(a), torch.signbit(b)))) if torch.is_tensor(a) else a == b

    assert all(bool(((part[k] == 0) & torch.signbit(part[k])).any()) for k in ("lat_q", "fe_q", "geo_q", "fe_final"))                              # (zeros with a minus sign)
    small = Compact(model, part)
    assert set(small.kept) == {"lat_q", "lat_hyp_q", "fe_q", "fe_hyp_q", "geo_q", "geo_hyp_q", "q_fe", "q_geo", "fe_final", "freq"}
    assert list(small) == list(part) and len(small) == len(part) and "lat_q" in small and "sites" not in small
    assert all(same(small[k], v) for k, v in part.items()) and small["lat_q"].dtype == torch.float32
    assert small.kept["lat_q"][1][0].dtype == torch.int8 and small.kept["fe_q"][1][0].dtype == torch.int16
    assert small.gb < 0.4 * small.before
    for s, keys in lean.T.STREAM_KEYS.items():
        a, b, few = lean.stream_view(part, s, device="cpu"), lean.stream_view(small, s, device="cpu"), stream_view(small, s, device="cpu")
        rows = {k: torch.randint(0, len(part[k]), (100,), generator=g) for k in keys}
        assert list(a) == list(b) and all(torch.equal(a[k][rows[k]], c[k][rows[k]]) for k in keys for c in (b, few))
        assert set(few) == {"n", "norm_xyz", "mask_fea", "mask_feq", "determ", "freq", "sn", *keys} and torch.equal(few["freq"], part["freq"])

    old, new = SM.Bank(), Bank()
    for m in (3000, 1, 5000):
        world, x = np.random.default_rng(m).normal(size=(m, 3)), torch.round(9 * torch.randn(m, 6, generator=g))
        old.add(world, x, torch.ones(6)), new.add(world, x, torch.ones(6))
    frame = (None, np.array([-4.0, -3.0, -4.0]), np.array([4.0, 4.0, 5.0]))
    for real in (True, False, True):
        head = SE.Reach("geo", real=real)
        a, b = SE.bank_view(head, old, frame), bank_view(head, new, frame)
        assert torch.equal(a.steps, b.steps) and np.array_equal(a.xyz, b.xyz) and [len(s) for s in new.steps] == [3000, 1, 5000] and all(torch.equal(s, c) for s, c in zip(old.steps, new.steps))
        assert new.steps[1].data_ptr() == b.steps[3000:].data_ptr() and len(new) == 8001 and SE.in_real(head) == real and a.workers == b.workers
    assert bank_view(head, Bank(), frame) is None and SE.bank_view(head, SM.Bank(), frame) is None

    odd = {**part, "lat_q": lat + 0.0}
    odd["lat_q"][7, 5] += 0.25
    small = Compact(model, odd)
    assert "lat_q" in small.small and torch.equal(small["lat_q"], odd["lat_q"]) and "lat_hyp_q" in small.kept
    assert whole(torch.tensor([[40000.0]]), torch.ones(1)) is None and whole(torch.tensor([[float("nan")]]), torch.ones(1)) is None


def test_fcgs_compact_reads_the_first_rows_as_the_whole_file_gives_them(tmp_path):
    """fcgs_compact.first_gaussians against fcgs_bridge.read_gaussians_cpu, for a cut inside a block, across blocks and beyond the file's end."""
    import numpy as np
    import torch
    from plyfile import PlyData, PlyElement

    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_compact as FC

    names = ["x", "y", "z", "nx", "ny", "nz", *(f"f_dc_{i}" for i in range(3)), *(f"f_rest_{i}" for i in range(45)), "opacity", *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]
    n = FC.PIECE + 5000
    v = np.empty(n, dtype=[(c, "f4") for c in names])
    for j, c in enumerate(names):
        v[c] = np.random.default_rng(j).normal(size=n)
    PlyData([PlyElement.describe(v, "vertex")]).write(str(tmp_path / "a.ply"))
    xyz, fea = fb.read_gaussians_cpu(tmp_path / "a.ply")
    for rows in (1000, FC.PIECE + 17, 10 ** 7):
        a, b = FC.first_gaussians(tmp_path / "a.ply", rows)
        assert len(a) == len(b) == min(rows, n) and torch.equal(a, xyz[:rows]) and torch.equal(b[:], fea[:rows]) and b[:].shape[1] == 56
        assert torch.equal(b[300: 70_000], fea[:rows][300: 70_000]) and len(b[n:]) == 0


def _whole_rows(stream, seed=9):
    """_combined_rows with what the memory R, the colours and the lie of the positions add."""
    import torch

    f, x, g = _combined_rows(stream, seed=seed)
    f["stats"] = torch.cat([f["stats"], torch.rand_like(f["stats"][..., :1])], -1)
    f.update(lay=torch.randn(len(x), 24, generator=g), apart=torch.cat([torch.randn(len(x), 64, 6, generator=g), torch.rand(len(x), 64, 4, generator=g)], -1),
             bare=(torch.arange(len(x)) % 9 == 0).float())
    if stream == "geo":
        f.update(like=36 * torch.rand(len(x), 64, 4, generator=g) ** 3, hue=torch.randn(len(x), 48, generator=g).clamp(-3, 3))
    return f, x, g


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_without_fm_reads_nothing_of_fm(stream, tmp_path):
    """gsclab.fcgs_without_fm: a head named `-FM` gives the same bits whatever FM and E084's head say (also where their fields are not even there), it still reads the memory, the
    row's own channels and the positions; block by block it gives the same mixtures; a head without the mark is fcgs_refined_train's; its mixtures go with its weights."""
    import torch

    from gsclab import fcgs_refined_train as RT
    from gsclab import fcgs_without_fm as W
    from gsclab.fcgs_refined_reader import RefinedReader

    f, x, g = _whole_rows(stream)
    x, C = x.float(), x.shape[1]
    torch.save({"mixtures": {stream: {"m": torch.randn(C, 4, generator=g), "ls": torch.rand(C, 4, generator=g) + 1, "lw": torch.log_softmax(torch.randn(C, 4, generator=g), -1)}}}, tmp_path / "m.pt")
    cfg = {"hidden": 32, "rep": 48, "emb": 16, "heads": 4, "key_dim": 16, "blocks": {"fea": 1, "feq": 1, "geo": 1}, "bare": True, "marginals": str(tmp_path / "m.pt")}
    made = {}
    for name in ("VPADKGL.att+AT", "FAKG.att"):
        r, plain = W.reader_of(name + W.MARK, stream, "R", 1, cfg), W.reader_of(name, stream, "R", 1, cfg)
        assert type(plain) is type(RT.reader_of(name, stream, "R", 1, cfg)) and isinstance(r, type(plain)) and r.bare
        assert all(torch.equal(a, b) for a, b in zip(plain.parameters(), r.parameters())) and len(list(r.parameters())) == len(list(plain.parameters()))
        with torch.no_grad():
            for p in r.parameters():
                p.add_(0.03 * torch.randn(p.shape, generator=g))
        made[name] = r
        of_fm = ("m", "ls", "lw", "y", "e", "lk", "A", "h", "logw", "lw_all", "top")
        other = {k: torch.randint(0, 64, v.shape, generator=g) if k == "top" else 3 * torch.randn(v.shape, generator=g) if k in of_fm else v for k, v in f.items()}
        other["stats"] = torch.cat([torch.randn(*f["stats"].shape[:-1], 2, generator=g), f["stats"][..., 2:]], -1)
        few = {k: v for k, v in f.items() if k not in W.UNREAD}
        with torch.no_grad():
            bits = r.bits(f, x)
            assert torch.isfinite(bits).all() and torch.equal(r.bits(other, x), bits) and torch.equal(r.bits(few, x), bits)
            reads = {"v": not r.blind, "lay": True, "apart": not r.blind, "logd": not r.blind}
            for key, does in reads.items():
                assert torch.equal(r.bits({**f, key: f[key] + torch.randn(f[key].shape, generator=g).round()}, x), bits) != does, (name, key)
            first, late = r.by_block.of == 0, r.by_block.of == len(r.by_block.here) - 1
            moved = r.bits(f, x + 3 * first.float())
            assert not torch.allclose(moved[:, late], bits[:, late], atol=1e-4)                     # (its own channels decoded before)
            whole, ev = r(few, x), r.begin(len(x), "cpu")
            for j in range(len(r.by_group.here)):
                now = r.group(few, j)
                for b in [b for b, k in enumerate(r.by_block.group.tolist()) if k == j]:
                    here = r.by_block.here[b]
                    assert all(torch.allclose(a, w[:, here], rtol=2e-3, atol=2e-3) for a, w in zip(r.block(now, ev, b), whole)), (name, b)
                    r.decoded(now, ev, b, x[:, here])
        r.bits(few, x).sum().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in r.parameters())
        with pytest.raises(FileNotFoundError):                                                    # (a file that is named and gone is an error; without a name: unit Gaussians)
            W.reader_of(name + W.MARK, stream, "R", 1, {**cfg, "marginals": str(tmp_path / "gone.pt")})
        again = W.reader_of(name + W.MARK, stream, "R", 1, {k: v for k, v in cfg.items() if k != "marginals"})
        assert not torch.equal(again.own_m, r.own_m)
        again.load_state_dict(r.state_dict())
        with torch.no_grad():
            assert torch.equal(again.bits(f, x), bits)
    assert isinstance(made["VPADKGL.att+AT"], RefinedReader) and not isinstance(made["FAKG.att"], RefinedReader)


def test_fcgs_without_fm_fits_the_channels_and_drops_what_nobody_reads(tmp_path, monkeypatch):
    """The channels' mixtures code made-up symbols in hardly more bits than their own distribution needs; a row file is held without FM's representation and its errors."""
    import torch

    from gsclab import fcgs_error_train as ET
    from gsclab import fcgs_without_fm as W
    from gsclab.fcgs_error_memory import LIVE, STREAMS, mixture_bits

    g = torch.Generator().manual_seed(3)
    n = 6000
    narrow, wide = torch.randn(n, generator=g) * 1.5 + 4, torch.randn(n, generator=g) * 30 - 20
    x = torch.round(torch.where(torch.rand(n, generator=g) < 0.6, narrow, wide)).short()
    three = torch.stack([x, torch.full_like(x, 7), torch.round(torch.randn(n, generator=g) * 6).short()], 1)       # (the second never moves)
    m, ls, lw, bits = W.fitted(three, steps=500)
    assert m.shape == ls.shape == lw.shape == (3, 4) and torch.allclose(lw.exp().sum(-1), torch.ones(3), atol=1e-5)
    for c in (0, 2):
        p = torch.unique(three[:, c], return_counts=True)[1].double() / n
        entropy = float(-(p * torch.log2(p)).sum())
        assert entropy < float(bits[c]) < entropy + 0.12, (c, entropy, float(bits[c]))
    assert bits[1] < 0.1 and abs(float((lw[1].exp() * m[1]).sum()) - 7) < 0.6
    assert torch.allclose(mixture_bits(three.float(), m[None], ls[None].exp(), lw[None].exp()).double().mean(0), bits, atol=2e-3)

    folder = tmp_path / "train"
    folder.mkdir()
    for k in range(2):
        item = {s: {"f": {"v": torch.zeros(5, 64, len(LIVE[s])), "m": torch.zeros(5, len(LIVE[s]), 4), **{key: torch.zeros(5, 2) for key in W.UNREAD}},
                    "x": torch.randint(-3, 4, (5, len(LIVE[s])), generator=g).short()} for s in STREAMS}
        ET.stored(item, folder / f"{k}.pt")
    seen = W.symbols_of(folder)
    assert {s: tuple(v.shape) for s, v in seen.items()} == {s: (10, len(LIVE[s])) for s in STREAMS}
    kept = W.light(folder / "0.pt")
    assert all(set(kept[s]["f"]) == {"v", "m"} and torch.equal(kept[s]["x"], seen[s][:5]) for s in STREAMS)
    spent = W.fit(folder, tmp_path / "out" / "m.pt", steps=20)
    got = W.marginals_of({"marginals": str(tmp_path / "out" / "m.pt")}, "geo")
    assert [tuple(t.shape) for t in got] == [(len(LIVE["geo"]), 4)] * 3 and len(spent["geo"]) == len(LIVE["geo"])
    with pytest.raises(FileNotFoundError):                             # (never unit Gaussians in the place of a file that is gone)
        W.marginals_of({"marginals": str(tmp_path / "gone.pt")}, "geo")
    assert float(W.marginals_of({"marginals": ""}, "geo")[1].abs().max()) == 0.0


def test_fcgs_without_fm_names_its_ten_scenes(monkeypatch):
    """`<set>@5/10`: the 5th scene by its name and every tenth after it, whatever the set's own order; other names give the set as it is."""
    from pathlib import Path

    from gsclab import fcgs_final
    from gsclab import fcgs_without_fm as W

    order = [(37 * k) % 100 for k in range(100)]
    plys = [Path(f"/models/{k:03d}/point_cloud/iteration_30000/point_cloud.ply") for k in order]
    monkeypatch.setattr(fcgs_final, "SETS", lambda name: {"some": plys}[name])
    assert [p.parents[2].name for p in W.plys_of("some@5/10")] == [f"{k:03d}" for k in range(4, 100, 10)]
    assert W.plys_of("some") == plys and [p.parents[2].name for p in W.plys_of("some@1/50")] == ["000", "050"]


def test_fcgs_without_fm_verdicts_on_made_up_records(tmp_path, monkeypatch):
    """E099's block: a, b and r from four heads' records of the same rows, the readings on both sides of the note's lines; the second stage counts the heads' coded bits against FM's
    ideal ones, on the scenes measured without FM only."""
    import json

    from gsclab.analysis import fcgs_learning_head as LH
    from gsclab.analysis import fcgs_without_fm as A

    share = {"fea": 14.0, "feq": 33.0, "geo": 53.0}

    def drawn(cuts: dict) -> dict:
        """Three scenes, a record a part; {arm: points it takes off FM}."""
        out = {}
        for i in range(3):
            fm = {s: [v * (i + 1) * w for w in (1, 1, 2, 2)] for s, v in share.items()}
            out[f"scene{i}"] = [{s: {"bits": {"FM": b, "M": b, **{a: [x * (1 - (c + 0.1 * i) / 100) for x in b] for a, c in cuts.items()}}, "fm0": 0.0, "part_rows": 1000, "drawn": 100}
                                 for s, b in fm.items()} for _ in range(i + 1)]
        return out

    def write(path, inside: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"fcgs": inside}))

    for seed in (0, 1):
        write(tmp_path / f"E092/stage1/R/seed{seed}/results.json", {"dev_rows": drawn({"FAKG.att": 5.0, "EPADKGL.att": 18.0})})
        write(tmp_path / f"E093/head/seed{seed}/results.json", {"dev_rows": drawn({"VPADKGL.att+AT": 23.0 + seed, "EPADKGL.att+AT": 22.0})})
    assert A.dev_rows(tmp_path) == {} and "まだない" in "\n".join(A.stage1_lines({}))
    write(tmp_path / "E099/train/seed0/results.json", {"dev_rows": drawn({"VPADKGL.att+AT-FM": 19.0, "FAKG.att-FM": -15.0})})
    one = A.dev_rows(tmp_path)
    assert list(one) == [0] and "判定は2つ揃ってから" in "\n".join(A.stage1_lines(one))
    write(tmp_path / "E099/train/seed1/results.json", {"dev_rows": drawn({"VPADKGL.att+AT-FM": 19.0, "FAKG.att-FM": -15.0})})
    per = A.dev_rows(tmp_path)
    assert [round(v, 6) for v in A.saved(per, "V")] == [23.5, 23.6, 23.7] and [round(v, 6) for v in A.saved(per, "V⁻", ("geo",), 3)] == [19.0, 19.1, 19.2]
    text = "\n".join(A.stage1_lines(per))
    assert "a = 4.500" in text and "r = 0.225" in text and "FMは、まだ要る" in text and "大部分を引き受けた" in text and "段3" in text and "揃ってから" not in text
    assert A.needed({"mean": 0.3, "se": 0.05}) == "FMは、もう要らない" and A.needed({"mean": 0.55, "se": 0.05}) == "境目にある" and A.needed({"mean": 0.65, "se": 0.05}) == "FMは、まだ要る"
    assert [A.overlap(r) for r in (0.33, 0.5, 0.67)] == ["記憶を読む頭が、FMの働きの大部分を引き受けた", "一部を引き受けた", "FMと記憶は、別のことを知っている"]

    monkeypatch.setattr(LH, "arms", lambda: {"still": "V", "learning": "V@l", "fresh": "V@f"})

    def scenes(ids, cuts: dict) -> dict:
        return {"scenes": {f"s{i}": {**{s: {"rows": 100 * (i + 1), "ideal": {"FM": 1e6 * (i + 1) * v}, "coded": {a: 1e6 * (i + 1) * v * (1 - (c + 0.05 * i) / 100) for a, c in cuts.items()}}
                                        for s, v in share.items()}, "gaussians": 100 * (i + 1)} for i in ids}}

    for seed in (0, 1):
        write(tmp_path / f"E093/scenes/seed{seed}/results.json", scenes(range(6), {"V": 23.0, "V@l": 24.0}))
        write(tmp_path / f"E093/fresh/seed{seed}/results.json", scenes(range(6), {"V@f": 22.0}))
        write(tmp_path / f"E099/scenes/seed{seed}/results.json", scenes((1, 3, 5), {A.WITHOUT["still"]: 19.0, A.WITHOUT["fresh"]: 14.0 if seed else 13.0}))
    got = A.runs(tmp_path)
    assert list(got) == [0, 1] and list(got[0]) == ["s1", "s3", "s5"] and set(got[0]["s1"]["fea"]) == {"FM", "still", "fresh", "still⁻", "fresh⁻"}
    text = "\n".join(A.stage2_lines(got))
    assert "+13.650" in text and "○・○・○" in text and "外で学習したFMより小さく書ける" in text and text.count("| まっさらな頭") == 2
    write(tmp_path / "E099/scenes/seed1/results.json", scenes((1, 3, 5), {A.WITHOUT["still"]: 19.0, A.WITHOUT["fresh"]: -1.0}))
    assert "×" in "\n".join(A.stage2_lines(A.runs(tmp_path))) and "どちらかは要る" in "\n".join(A.stage2_lines(A.runs(tmp_path)))
    assert A.block(tmp_path).count("###") == 3


def _spz_scene(path, n, seed=0):
    """A .ply of n Gaussians like a trained scene's: clumps in space, neighbours alike; and its rows as fcgs_bridge gives them."""
    import numpy as np
    from plyfile import PlyData, PlyElement

    from gsclab import fcgs_compact as FC

    rng = np.random.default_rng(seed)
    of = rng.integers(0, 40, n)
    names = ["x", "y", "z", "nx", "ny", "nz", *(f"f_dc_{i}" for i in range(3)), *(f"f_rest_{i}" for i in range(45)), "opacity", *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]
    wide = {"x": 4, "y": 4, "z": 4, "o": 3, "s": 1, "r": 1, "f": 0.3}
    v = np.empty(n, dtype=[(c, "f4") for c in names])
    for c in names:
        w = wide.get(c[0], 0.0) if c not in ("nx", "ny", "nz") else 0.0
        v[c] = (rng.normal(size=40) * w)[of] + 0.15 * w * rng.normal(size=n) - (4 if c[0] == "s" else 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")]).write(str(path))
    xyz, fea = FC.first_gaussians(path, n)
    return xyz, fea[:]


def test_spz_base_symbols_are_the_bytes_that_the_format_stores(tmp_path):
    """spz_base.symbols against load-spz.cc's packGaussians written out number by number; the bytes come back from the symbols; the colours that geo's heads read are the decoded ones."""
    import numpy as np
    import torch

    from gsclab import spz_base as SB
    from gsclab.fcgs_colours import STEP as UNIT

    xyz, fea = (t.numpy().copy() for t in _spz_scene(tmp_path / "a" / "point_cloud.ply", 400))
    fea[:3, 3:48] = [[-1.1], [1.1], [0.0]]                              # (beyond both ends, and zero)
    fea[3, 52:56], fea[4, 52:56], fea[5, 52:56] = [0, 0, 0, -2], [0.5, 0.5, -0.5, 0.5], [1, 0, 0, 0]
    fea[6:9, 48], fea[6:9, 49:52] = [30, -30, 0], [[-20], [9], [-10]]
    xyz[:2] = [[0.5 / 4096, -0.5 / 4096, 1.49 / 4096], [100.25, -100.25, 0]]
    got = SB.symbols(xyz, fea)
    f32, near = np.float32, lambda x: float(np.sign(x) * np.floor(abs(float(x)) + 0.5))
    byte = lambda x: int(min(max(near(x), 0), 255))                    # noqa: E731
    order = [1, 2, 3, 0]                                                # w x y z -> x y z w
    for i in range(len(xyz)):
        assert got["at"][i].tolist() == [int(near(f32(c) * f32(4096))) for c in xyz[i]]
        colours = [byte(f32(c) * f32(38.25) + f32(127.5)) for c in fea[i, :3]]
        assert (got["feq"][i, :3] + 128).tolist() == colours
        for k, c in enumerate(fea[i, 3:48]):
            bucket = 8 if k < 9 else 16
            q = int((int(near(f32(c) * f32(128))) + 128 + bucket // 2) / bucket) * bucket                          # (C++ divides towards zero)
            assert min(128 + int(got["feq"][i, 3 + k]) * bucket, 255) == min(max(q, 0), 255), (i, k)
        assert got["geo"][i, 0] + 128 == byte(255 / (1 + np.exp(-np.float64(fea[i, 48]))))
        assert (got["geo"][i, 1:4] + 128).tolist() == [byte((f32(c) + f32(10)) * f32(16)) for c in fea[i, 49:52]]
        q = fea[i, 52:56][order].astype(np.float64)
        q = q / np.linalg.norm(q)
        big = int(np.abs(q).argmax())
        rest = [(1 if (q[k] < 0) == (q[big] < 0) else -1) * int(511 * abs(q[k]) / np.sqrt(0.5) + 0.5) for k in range(4) if k != big]
        assert got["geo"][i, 4:].tolist() == [big, *rest], i
    assert got["feq"].dtype == got["geo"].dtype == np.int16 and np.abs(got["geo"][:, 5:]).max() <= 511
    at, seen = (t.numpy() for t in SB.restored(got))
    back, top = SB.symbols(at, seen), np.sort(np.abs(seen[:, 52:]), 1)  # (what the format's reader gives is coded as the same symbols again)
    same = (top[:, 3] - top[:, 2] > 0.004) & (np.abs(got["geo"][:, 0]) < 127)                       # (two numbers of a rotation that are nearly as large may change places)
    assert np.array_equal(back["at"], got["at"]) and np.array_equal(back["feq"], got["feq"]) and np.array_equal(back["geo"][same][:, :5], got["geo"][same][:, :5]) and same.sum() > 300
    assert np.abs(back["geo"][same][:, 5:] - got["geo"][same][:, 5:]).max() <= 1
    seen = SB.colours(torch.from_numpy(got["feq"])).double() * UNIT
    inside = torch.from_numpy(np.abs(fea[:, :48]) < 0.85)
    off = (seen - torch.from_numpy(fea[:, :48]).double()).abs()
    most = torch.tensor([0.5 / 38.25] * 3 + [4.5 / 128] * 9 + [8.5 / 128] * 36).double() + 2e-3 + 1e-3 * seen.abs()
    assert bool((off <= most)[inside].all()) and int(inside.sum()) > 15000


def _counting_coder(monkeypatch):
    """FCGS's arithmetic coder runs on the card only: here a run's bytes are its intervals' information, rounded up."""
    import sys
    from types import SimpleNamespace

    import torch

    from gsclab.fcgs_coded_sizes import FULL

    def encode(sym, table, run, n, _):
        width = ((table[:, 1] - table[:, 0]).double() * (FULL - 2)).round() + 1
        return None, torch.ceil(-torch.log2(width / FULL).view(-1, run).sum(1) / 8).long()

    monkeypatch.setitem(sys.modules, "arithmetic", SimpleNamespace(arithmetic_encode=encode))


def test_spz_base_rows_are_what_the_decoder_has(tmp_path, monkeypatch):
    """Three parts of a small scene: a row file's rows are the scene measurement's (the same bits under a head without FM), nothing in them knows a symbol that is decoded later, the bits of
    whole streams and the coder's agree, and a scene's record adds its parts up."""
    import numpy as np
    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_passes
    from gsclab import fcgs_without_fm as WF
    from gsclab import spz_base as SB

    for module, names in ((CT, ("STREAMS", "reader_of")), (SB.ET, ("STREAMS", "loaded")), (WF, ("STREAMS",)), (fcgs_passes, ("STREAMS", "answer"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))    # (given back after the test)
    monkeypatch.setattr(SB, "STEP", 9000)
    _counting_coder(monkeypatch)
    monkeypatch.setattr(SB, "position_bytes", len)
    ply = tmp_path / "scene" / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    xyz, fea = _spz_scene(ply, 21_000)
    parts = [SB.part_of(xyz[k * 9000: (k + 1) * 9000], fea[k * 9000: (k + 1) * 9000]) for k in range(3)]
    marginals = {s: WF.fitted(torch.cat([p[s] for p in parts]), steps=300)[:3] for s in SB.STREAMS}
    torch.save({"mixtures": {s: dict(zip(("m", "ls", "lw"), v)) for s, v in marginals.items()}}, tmp_path / "m.pt")
    cfg = {"seed": 1, "memory": "R", "reach": {"bank": True, "grow": 0.125, "real": True}, "file_rows": 2048, "hidden": 24, "rep": 48, "emb": 16, "heads": 4, "key_dim": 16, "blocks": {"feq": 1, "geo": 1},
           "bare": True, "marginals": str(tmp_path / "m.pt")}
    SB.install(cfg)
    assert CT.STREAMS == ("feq", "geo") and SB.parts_in(ply) == 3
    arms = ["VPADKGL.att+AT-FM", "FAKG.att-FM"]
    readers = CT.readers_of(arms, "R", 1, cfg)
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for per in readers.values():
            for r in per.values():
                r.eval()
                for p in r.parameters():
                    p.add_(0.02 * torch.randn(p.shape, generator=g))
    head = SB.reach(cfg)
    assert [p["n"] for p in parts] == [9000, 9000, 3000]
    for k, p in enumerate(parts):                                       # (a part holds its Gaussians, in another order)
        at = np.floor(xyz[k * 9000: k * 9000 + p["n"]].double().numpy() * 4096 + 0.5).astype(int)
        assert np.abs(np.array(sorted(map(tuple, p["at"].tolist()))).astype(float).sum(0) - at.sum(0)).max() < 200 and len({tuple(v) for v in at.tolist()} ^ {tuple(v) for v in p["at"].tolist()}) < 200
    answers, sums = fcgs_passes.Answers(False), []
    for k in range(2):
        rec = SB.part_bits(readers, SB.Places(head, parts[: k + 1], "cpu"), k, answers, 2048, marginals)
        item = SB.drawn_rows(head, parts[: k + 1], 10 ** 6, torch.Generator().manual_seed(0))      # (every row)
        SB.ET.stored(item, tmp_path / "all.pt")
        whole = SB.ET.loaded(tmp_path / "all.pt")
        assert {"m", "ls", "lw", "A", "h", "top", "logw"} <= set(whole["geo"]["f"]) and whole["feq"]["f"]["logd"].data_ptr() == whole["geo"]["f"]["logd"].data_ptr()
        bare = whole["geo"]["f"]["bare"] > 0.5
        assert int(bare.sum()) == (1500 if k == 0 else 0) and set(whole["geo"]["f"]["gap"].unique().tolist()) == ({0, 1, 2, 3, 4} if k else {0, 1, 2, 4})       # (3: the parts before)
        drawn = SB.ET.file_bits(readers, whole, "cpu", answers=answers)
        for s in SB.STREAMS:
            assert torch.equal(whole[s]["x"], parts[k][s]) and rec[s]["rows"] == 9000
            for a, name in (("FM", "FM"), *((a, a) for a in arms)):
                assert abs(sum(drawn[s]["bits"][name]) / rec[s]["ideal"][a] - 1) < 1e-4, (k, s, a)
            assert sum(drawn[s]["bits"]["M"]) <= sum(drawn[s]["bits"]["FM"]) * (1 + 1e-6)           # (a memory's own mixture is not there: its share is 3e-7)
            more = {a: rec[s]["coded"][a] / rec[s]["ideal"][a] for a in arms}                       # (files of 2,048 rows and a channel: 128 bits of head each)
            assert all(1.0 < v < 1.05 for v in more.values()), (s, k, more)
        sums.append(rec)
    # what is decoded later is never read: the last sub-stage's symbols of both streams, and geo's for feq
    at = SB.Places(head, parts[:2], "cpu")
    rows = np.arange(5000, 6000)
    found = at.pos.near(rows, 64)
    first = {s: at.features(s, torch.from_numpy(rows), found, at.pos.offsets(rows, found)) for s in SB.STREAMS}
    other = {**parts[1], "feq": parts[1]["feq"].clone(), "geo": parts[1]["geo"].clone(), "tint": parts[1]["tint"]}
    other["feq"][6000:] += 5
    other["geo"][5120:] -= 3
    at = SB.Places(head, [parts[0], other], "cpu")
    second = {s: at.features(s, torch.from_numpy(rows), found, at.pos.offsets(rows, found)) for s in SB.STREAMS}
    assert all(torch.equal(first[s][k], second[s][k]) for s in SB.STREAMS for k in first[s]) and set(first["geo"]) - set(first["feq"]) == {"like", "hue"}
    own = at.last["cum"][2] + 2048
    assert found["i"].max() < 9000 and bool((found["bank"] | (found["i"] < own)).all())
    total = SB.scene_record(readers, cfg, ply, answers, marginals, device="cpu")
    assert total["parts"] == 3 and total["gaussians"] == total["positions"] == 21_000 and total["geo"]["rows"] == 21_000
    assert all(total["feq"]["ideal"][a] > sum(r["feq"]["ideal"][a] for r in sums) for a in arms)


def test_spz_base_trains_and_learns_on_small_scenes(tmp_path, monkeypatch):
    """The way of the experiment on the CPU: row files of three scenes, the channels' mixtures, a few steps of a head with and one without the memory, the coordinates, and dev's records."""
    import json

    import torch

    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_final, fcgs_passes, main_memory
    from gsclab import fcgs_without_fm as WF
    from gsclab import spz_base as SB

    for module, names in ((CT, ("STREAMS", "reader_of")), (SB.ET, ("STREAMS", "loaded", "splits")), (WF, ("STREAMS",)), (fcgs_passes, ("STREAMS", "answer")), (fcgs_final, ("reader_of",))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(SB, "STEP", 6000)
    _counting_coder(monkeypatch)
    monkeypatch.setattr(SB, "position_bytes", len)
    monkeypatch.setattr(main_memory, "wait_for", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    plys = [tmp_path / f"{'abc'[k] * 12}" / "point_cloud" / "iteration_30000" / "point_cloud.ply" for k in range(3)]
    for k, ply in enumerate(plys):
        _spz_scene(ply, 7000 + 500 * k, seed=k)
    monkeypatch.setattr(SB.ET, "splits", lambda: {"train": plys[:2], "dev": plys[2:]})
    cfg = {"seed": 0, "memory": "R", "rows_dir": str(tmp_path / "rows"), "rows": 512, "reach": {"bank": True, "grow": 0.125, "real": True}, "file_rows": 2048, "bare": True, "colours": True, "sites": True,
           "blocks": {"feq": 1, "geo": 1}, "hidden": 16, "rep": 48, "emb": 16, "heads": 4, "key_dim": 16, "steps": 4, "batch": 32, "pass_rows": 16, "graphs": False, "lr": 1e-3, "constants_lr": 10,
           "clip": 1.0, "train_scenes": 2, "buffer_scenes": 2, "refresh_every": 2, "log_every": 2, "curve_every": 2, "save_every": 2, "curve_scenes": 1, "arms": "VPADKGL.att+AT-FM,FAKG.att-FM",
           "marginals": str(tmp_path / "m.pt")}
    (tmp_path / "c.yaml").write_text(json.dumps(cfg))
    for split, files in (("train", 2), ("dev", 2)):
        assert SB.main(["rows", str(tmp_path / "c.yaml"), f"split={split}"]) == 0
        assert len(list((tmp_path / "rows" / "seed0" / split).glob("*.pt"))) == files
    assert SB.make_rows({**cfg, "split": "dev"})["made"] == 0
    assert SB.main(["marginals", str(tmp_path / "c.yaml")]) == 0
    out = tmp_path / "out"
    assert SB.main([str(tmp_path / "c.yaml"), "mode=train", f"data.model_path={out}"]) == 0
    got = json.loads((out / "results.json").read_text())["fcgs"]
    rec, = got["dev_rows"].values()
    assert len(rec) == 2 and set(rec[0]) == {"feq", "geo"} and set(rec[0]["geo"]["bits"]) == {"FM", "M", "VPADKGL.att+AT-FM", "FAKG.att-FM"}
    assert rec[0]["geo"]["part_rows"] == 6000 and rec[1]["geo"]["part_rows"] == 2000 and rec[0]["geo"]["drawn"] == 512
    assert SB.main([str(tmp_path / "c.yaml"), "mode=coordinates", f"checkpoint={out / 'checkpoint.pt'}", "arms=VPADKGL.att+AT-FM", f"data.model_path={tmp_path / 'coordinates'}"]) == 0
    made = torch.load(out / "coordinates.pt", weights_only=True)["VPADKGL.att+AT-FM"]
    assert set(made) == {"feq", "geo"} and all(v and all(len(t) == 4 for t in v.values()) for v in made.values())
    way = "VPADKGL.att+AT-FM@head=1e-3+const=10+decay=300+ramp=64+mean=1+white=1"
    monkeypatch.setattr(CT, "load_readers", lambda path, arms, device="cpu", old=CT.load_readers: old(path, arms, "cpu"))
    monkeypatch.setattr(fcgs_final, "reader_of", WF.reader_of)
    names = ["VPADKGL.att+AT-FM", way, "VPADKGL.att+AT-FM@head=1e-3+fresh=1+mean=1+replay=1"]
    readers, trained, _ = fcgs_final.asked_readers(str(out / "checkpoint.pt"), names, names, 0, lambda c: (None, None, None))
    marginals = {s: WF.marginals_of(trained, s) for s in SB.STREAMS}
    readers["untaught"] = {s: r.eval() for s, r in CT.readers_of(names[:1], "R", 0, trained)[names[0]].items()}
    record = SB.scene_record(readers, trained, plys[2], fcgs_passes.Answers(False), marginals, device="cpu")
    bits = {a: record["feq"]["ideal"][a] + record["geo"]["ideal"][a] for a in ("FM", "untaught", *names)}
    assert bits[way] < bits[names[0]] < bits["untaught"] and bits[names[2]] < bits["untaught"]      # (four steps have taught the head a little; the scene teaches it more)


def test_spz_base_analysis_reads_the_note_s_rules(tmp_path):
    """E100's readings on made-up scenes: every line of the note by numbers that call for it, a missing stage left out, the general compressors' best chosen per scene and stream."""
    from gsclab.analysis import spz_base as A

    fresh, learning = "@head=1e-3+fresh=1+mean=1", "@head=1e-3+const=10+white=1"
    v, f = "VPADKGL.att+AT-FM", "FAKG.att-FM"
    assert [A.way(a) for a in (v, f, v + fresh, f + fresh, v + learning)] == ["V still", "F still", "V fresh", "F fresh", "V learning"]
    noise = {"a": 1.0, "b": 1.01, "c": 0.99}

    def written(arms: dict, stage: str) -> None:                       # {arm: bytes a Gaussian of both streams together}
        for seed in (0, 1):
            scenes = {k: {"gaussians": 1000, "positions": 4000, **{s: {"rows": 1000, "ideal": {"FM": 64000.0}, "coded": {a: 4 * b * 1000 * (n if a.startswith("V") else 1.0) for a, b in arms.items()}}
                                                                   for s in ("feq", "geo")}} for k, n in noise.items()}
            path = tmp_path / stage / f"seed{seed}" / "results.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"fcgs": {"scenes": scenes}}))

    tools = {"histograms": 1.0, "xz planes": 6500, "xz rows": 6400, "zstd planes": 7000}
    others = {k: {"gaussians": 1000, "spz3": 25000, "spz4": {"positions": 7000, "alphas": 1000, "colors": 3000, "scales": 3000, "rotations": 4000, "sh": 6000}, "feq": tools, "geo": {**tools, "xz rows": 6600}}
              for k in noise}
    assert A.best_of(others["a"], "feq") == (6400, "xz rows") and A.best_of(others["a"], "geo") == (6500, "xz planes")
    assert "まだない" in A.block(tmp_path)
    written({v + fresh: 10.0, f + fresh: 13.0}, "stage1")
    (tmp_path / "other_coders.json").write_text(json.dumps(others))
    text = A.block(tmp_path)
    assert "H100-M（段1" in text and "復号済みの行を読む得は、FCGSの記号に限らない" in text and "はっきり小さい" in text and "H100-S" not in text and "段2" not in text
    assert "| まっさらな頭、記憶あり | 5.000 | 5.000 | 10.000 | 14.000 |" in text and "| SPZ 版4（形式そのもの） | 9.000 | 8.000 | 17.000 | 24.000 |" in text
    for memory, general, words in ((12.0, None, "SPZでも効くが、小さい"), (13.5, None, "SPZでは効かない"), (12.0, None, "差は小さい"), (13.2, None, "汎用の圧縮器に勝てない")):
        written({v + fresh: memory, f + fresh: 13.0}, "stage1")
        assert words in A.block(tmp_path), (memory, words)
    written({v + fresh: 10.0, f + fresh: 13.0}, "stage1")
    for own, words in ((9.5, "学んだ読み方は要る"), (9.97, "小さな効き目"), (10.03, "シーンの中だけで学べる"), (10.4, "シーンの中だけで育てた頭のほうが小さい")):
        written({v: 10.1, f: 12.5, v + learning: own}, "stage2")
        text = A.block(tmp_path)
        assert words in next(line for line in text.splitlines() if "H100-S" in line) and "H100-M（段2" in text, (own, text)


def _indices_that_collide(loss, filling):
    """The indexing steps on the way back from `loss` whose gradient adds several numbers to one place (their order is the card's, unless something sorts them). `filling`: the place that only
    fills up the groups with fewer channels than the largest; what reaches it is thrown away."""
    import torch

    seen, todo, found = set(), [loss.grad_fn], []
    while todo:
        fn = todo.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        if fn.name() == "IndexBackward0":
            at = [i for i in fn._saved_indices if i is not None]
            at = torch.stack([i.flatten() for i in torch.broadcast_tensors(*at)]) if at[0].dtype != torch.bool else torch.zeros(1, 0)     # (several indices together are one place)
            at = at[:, (at != filling).all(0)]
            if at.unique(dim=1).shape[1] < at.shape[1]:
                found.append(at)
        todo += [f for f, _ in fn.next_functions]
    return found


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_fused_mixture_is_the_head_s_own(stream, monkeypatch):
    """gsclab.fcgs_fused_kernels: the form of a head that can be fused gives the head's bits and slopes, also with the averages as sums (as inside a compiled function); with it no gradient of a
    learner reaches one place from several channels through an index (what the card would add up in any order), as it does in the reader's own words where a channel group's numbers are handed to its
    channels."""
    import torch

    from gsclab import fcgs_combined_reader as CR
    from gsclab import fcgs_fused_kernels as K
    from gsclab import fcgs_local
    from gsclab.fcgs_head_learning import LearningReader

    for module, name in ((CR.CombinedReader, "mixture"), (fcgs_local, "steps_of"), (torch.compiler, "is_compiling")):
        monkeypatch.setattr(module, name, getattr(module, name))        # (put back at the end)
    head, f, x, out, q, _ = _late_case(stream, "AT", own=False)
    learner = LearningReader(head, {"head": 1e-3, "fm": 1e-4}, 1024, heads_out=out, graphs=False)
    learner.begin_stream(0, q)
    whole, got = lambda ts: torch.cat([t.flatten() for t in ts]).double(), {}  # noqa: E731
    for name in ("own", "fusable", "compiling"):
        K.ask(name != "own")
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: name == "compiling")
        with torch.enable_grad():
            bits = learner.bits(f, x)
            collide = _indices_that_collide(bits.sum(), x.shape[1])
            slopes = torch.autograd.grad(bits.sum(), [p for ps in learner.clipped for p in ps], allow_unused=True)
        got[name] = bits.detach(), [s for s in slopes if s is not None], collide
    bits, slopes, collide = got.pop("own")
    assert collide
    for bits2, slopes2, collide2 in got.values():
        assert not collide2 and len(slopes) == len(slopes2) > 20 and torch.allclose(bits, bits2, atol=2e-4, rtol=1e-5)
        assert float((whole(slopes) - whole(slopes2)).norm() / whole(slopes).norm()) < 1e-4
    K.ask(False)
    assert CR.CombinedReader.mixture is K.AS_WRITTEN and fcgs_local.steps_of is K.ELIMINATION


def test_fcgs_fused_kernels_leave_the_elimination_whole(monkeypatch):
    """The regression's elimination is one step of a compiled function's graph with the very bits of fcgs_local's own; a head's bits and slopes come through the compiler's tracing (no kernels are
    made here) in one graph; the tensor cores' switch is put back."""
    import torch

    from gsclab import fcgs_combined_reader as CR
    from gsclab import fcgs_fused_kernels as K
    from gsclab import fcgs_local

    for module, name in ((CR.CombinedReader, "mixture"), (fcgs_local, "steps_of")):
        monkeypatch.setattr(module, name, getattr(module, name))
    a = torch.randn(5, 9, 7, generator=torch.Generator().manual_seed(1))
    P = a.transpose(1, 2) @ a + 0.1 * torch.eye(7)
    assert all(torch.equal(u, v) for u, v in zip(K.steps_of(P), K.ELIMINATION(P)))
    head, f, x, *_ = _late_case("geo", "AT", own=False)
    head.requires_grad_(True)
    seen = []

    def backend(graph, inputs):
        seen.append(graph)
        return graph

    def asked(ask) -> tuple:
        bits = ask(f, x)
        return bits.detach(), [g for g in torch.autograd.grad(bits.sum(), list(head.parameters()), allow_unused=True) if g is not None]

    K.ask(True)
    plain, traced = asked(head.bits), asked(torch.compile(head.bits, backend=backend, fullgraph=True))
    nodes = [node for part in seen[0].modules() if isinstance(part, torch.fx.GraphModule) for node in part.graph.nodes]                    # (the regression has a gradient of its own: a part)
    assert len(seen) == 1 and sum("steps_of" in str(node.target) for node in nodes) == 1
    assert torch.allclose(plain[0], traced[0], atol=2e-4, rtol=1e-5) and len(plain[1]) == len(traced[1]) > 20
    one, two = (torch.cat([g.flatten() for g in got[1]]).double() for got in (plain, traced))
    assert float((one - two).norm() / one.norm()) < 1e-4
    was = torch.backends.cuda.matmul.allow_tf32
    with pytest.raises(KeyError), K.tensor_cores():
        assert torch.backends.cuda.matmul.allow_tf32
        raise KeyError
    assert torch.backends.cuda.matmul.allow_tf32 == was


def test_fcgs_fused_elimination_is_one_kernel_with_the_same_bits():
    """On the card gsclab.fcgs_fused_kernels.steps_of is one kernel: the very bits of fcgs_local.steps_of for the heads' sizes, for a matrix that is not positive definite too, also when it is
    captured in a CUDA graph; another precision takes PyTorch's own kernels."""
    import torch

    from gsclab import fcgs_fused_kernels as K

    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    gen = torch.Generator("cuda").manual_seed(1)
    for n, D, rank in ((512, 57, 80), (300, 57, 40), (700, 25, 30), (900, 17, 12), (3, 1, 2)):
        a = torch.randn(n, rank, D, device="cuda", generator=gen) * torch.rand(n, 1, D, device="cuda", generator=gen).exp()
        P = a.transpose(1, 2) @ a / rank + (1e-3 if rank > D else 0.0) * torch.eye(D, device="cuda")
        P = torch.tril(P) + torch.tril(P, -1).transpose(1, 2)                                                                # (symmetric to the last bit)
        want = K.ELIMINATION(P)
        assert all(torch.equal(u, v) for u, v in zip(want, K.steps_of(P))), (n, D, rank)
        assert D == 1 or not P.transpose(1, 2).is_contiguous()
        assert all(torch.equal(u, v) for u, v in zip(want, K.steps_of(P.transpose(1, 2)))), (n, D, rank)
    got, graph = [torch.zeros_like(P), torch.zeros_like(P)], torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for u, v in zip(got, K.steps_of(P)):
            u.copy_(v)
    assert not any(bool(v.any()) for v in got)
    graph.replay()
    assert all(torch.equal(u, v) for u, v in zip(want, got))
    assert all(torch.equal(u, v) for u, v in zip(K.ELIMINATION(P.double()), K.steps_of(P.double())))


def test_fcgs_fast_codec_reads_and_factors_with_the_same_bits():
    """gsclab.fcgs_fast_codec, on the card: the lanes' rounds as one kernel read what the encoder wrote, with the states and the place that PyTorch's kernels leave after every block, rows that are not in
    the file included; the factors as one kernel have the bits of fcgs_block_reader.factor; both also when a CUDA graph has captured them."""
    import numpy as np
    import torch

    from gsclab import fcgs_block_reader, fcgs_lanes
    from gsclab import fcgs_fast_codec as FC

    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    g, lanes = torch.Generator("cuda").manual_seed(1), 512
    enc, blocks = fcgs_lanes.Encoder(lanes), []
    for n, short, levels in ((8192, 0, 2), (8192, 0, 3), (8192, 5000, 17), (8192, 0, 64), (4096, 511, 250), (512, 1, 9), (8192, 8191, 30)):
        mean, wide = levels * (0.5 + 0.2 * torch.randn(n, 1, device="cuda", generator=g)), 0.02 + levels / 8 * torch.rand(n, 1, device="cuda", generator=g)
        probs, size = torch.softmax(torch.randn(n, 3, device="cuda", generator=g), -1), 2 ** (levels - 1).bit_length()
        t = fcgs_lanes.table(mean + wide * torch.randn(n, 3, device="cuda", generator=g), wide.expand(n, 3), probs, torch.zeros((), device="cuda"), torch.tensor(levels, device="cuda"), size)
        level, counted = (mean + wide * torch.randn(n, 1, device="cuda", generator=g)).round().long().clamp(0, levels - 1), torch.arange(n, device="cuda") < n - short
        start = torch.gather(t, 1, level)
        freq = torch.gather(t, 1, level + 1) - start
        enc.block(start[: n - short, 0].cpu().numpy(), freq[: n - short, 0].cpu().numpy())
        blocks.append((t, counted, torch.where(counted, level[:, 0], 0)))
    data = enc.bytes()
    plain, fast, kept = (fcgs_lanes.Decoder(len(data) + 40, lanes, "cuda") for _ in range(3))
    for d in (plain, fast, kept):
        d.load(data)
    for t, counted, level in blocks:
        want, got = FC.PLAIN_BLOCK(plain, t, counted), FC.block(fast, t, counted)
        assert torch.equal(want, level) and torch.equal(got, level) and torch.equal(plain.x, fast.x) and torch.equal(plain.at, fast.at)
        graph, out = torch.cuda.CUDAGraph(), torch.full_like(level, -1)
        with torch.cuda.graph(graph):
            out.copy_(FC.block(kept, t, counted))
        assert bool((out == -1).all())
        graph.replay()
        assert torch.equal(out, level) and torch.equal(kept.x, fast.x)
    for d in (plain, fast, kept):
        d.done()
    assert len(data) == 8 * lanes + 4 * int(fast.at) and np.frombuffer(data, "<u8", lanes).min() >= fcgs_lanes.LOW
    for n, D, rank in ((512, 57, 80), (300, 57, 40), (700, 25, 30), (900, 17, 12), (3, 1, 2)):
        a = torch.randn(n, rank, D, device="cuda", generator=g) * torch.rand(n, 1, D, device="cuda", generator=g).exp()
        P = a.transpose(1, 2) @ a / rank + (1e-3 if rank > D else 0.0) * torch.eye(D, device="cuda")
        want, got = FC.PLAIN_FACTOR(P.clone()), FC.factor(P)
        assert torch.equal(want, got), (n, D, rank)
    out, graph = torch.zeros_like(P), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(FC.factor(P))
    graph.replay()
    assert torch.equal(out, want)
    FC.install()
    try:
        assert fcgs_lanes.Decoder.block is FC.block and fcgs_block_reader.factor is FC.factor
    finally:
        FC.install(False)
    assert fcgs_lanes.Decoder.block is FC.PLAIN_BLOCK and fcgs_block_reader.factor is FC.PLAIN_FACTOR


def test_fcgs_fused_takes_the_measurement_s_place(monkeypatch):
    """gsclab.fcgs_fused: gsclab.fcgs_final's parts with the fused answers in the place of its own, a function for each reader; its main is fcgs_final's; a kernel keeps the first of its
    configurations."""
    from types import SimpleNamespace

    import torch
    from torch._inductor.runtime import triton_heuristics as TH

    from gsclab import fcgs_combined_reader as CR
    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_final as FN
    from gsclab import fcgs_fused as FU
    from gsclab import fcgs_fused_kernels as K
    from gsclab import fcgs_local, fcgs_passes
    from gsclab import fcgs_replay as RP
    from gsclab import fcgs_third_stage as TS

    for module, name in ((CT, "reader_of"), (CT, "asked_readers"), (CT, "plys_of"), (CT.SE, "parts_of"), (fcgs_passes, "answer"), (FN, "install"), (CR.CombinedReader, "mixture"),
                         (fcgs_local, "steps_of"), (RP.ReplayingReader, "_pass"), (RP, "words_of")):
        monkeypatch.setattr(module, name, getattr(module, name))        # (put back at the end)
    asked, stored = [], {}
    monkeypatch.setattr(TH, "cached_autotune", lambda sizes, configs, *a, **k: asked.append((sizes, configs, k["filename"])))
    monkeypatch.setattr(TH, "unique_configs", lambda configs: list(dict.fromkeys(configs)))
    keeper = lambda filename: SimpleNamespace(save=lambda config, ns: stored.update({filename: config}))  # noqa: E731
    monkeypatch.setattr(TH, "check_autotune_cache", lambda configs, filename, meta: ([stored[filename]] if filename in stored else configs, keeper(filename), {}))
    made = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: (made.append(kw), fn)[1])
    monkeypatch.setattr(CT, "main", lambda argv: argv)
    monkeypatch.setattr(FN.T, "load_config", lambda path, overrides: {"mode": "scenes"})
    assert FU.main(["config.yaml", "mode=scenes"]) == ["config.yaml", "mode=scenes"]
    assert CT.asked_readers is FN.asked_readers and isinstance(fcgs_passes.answer, FU.FusedAnswer) and CR.CombinedReader.mixture is not K.AS_WRITTEN
    stored["timed.py"] = "b"
    for _ in range(2):
        TH.cached_autotune([8], ["a", "b", "a"], {}, None, filename="timed.py", inductor_meta={})
        TH.cached_autotune([8], ["a", "b"], {}, None, filename="new.py", inductor_meta={})
        K.settle()                                                      # (a second time changes nothing)
    assert asked == [([8], ["a", "b"], "timed.py"), ([8], ["a"], "new.py"), ([8], ["a", "b"], "timed.py"), ([8], ["a", "b"], "new.py")] and stored == {"timed.py": "b", "new.py": "a"}
    # (what a timing picked is found by the compiler's own look; without one the first is taken, and is found from then on)
    q = torch.ones(8)
    for own in (False, True):
        head, f, x, *_ = _late_case("geo", "AT", own=own)
        with torch.no_grad():
            for _ in range(2):
                bits, edges = fcgs_passes.answer(head, f, x, q)
            again = TS.answer(head, f, x, q)
        assert torch.equal(bits, again[0]) and torch.equal(edges, again[1])
    assert made == [{"fullgraph": True, "dynamic": False}] * 2
    seen = []                                                           # (a learner's passes go to the tensor cores with `fuse=1` only)
    monkeypatch.setattr(FU, "PASS", lambda learner: seen.append(torch.backends.cuda.matmul.allow_tf32))
    for fused in (None, print):
        RP.ReplayingReader._pass(SimpleNamespace(fused=fused))
    assert seen == [False, True] and RP.words_of({"head": 1e-3, "geo:head": 3e-3}, "geo") == {"head": 3e-3, "fuse": 1}               # (every arm that learns, under its own name)
    learner = RP.learning({"geo": head}, {"head": 1e-3, "fm": 1e-4}, {"geo": SimpleNamespace(heads_out=_late_case("geo", "AT")[3])}, {"constants_lr": 10, "clip": 1.0}, 1024)["geo"]
    assert learner.fused is not None and ", fused" in learner.way
    monkeypatch.setattr(FN, "SETS", lambda name: [Path(f"{name}/{i}") for i in range(7)])
    assert CT.plys_of is FU.plys_of and FU.plys_of("dev") == [Path(f"dev/{i}") for i in range(7)] and FU.plys_of("dev@6") == [Path("dev/5"), Path("dev/6")]
    assert FU.plys_of("dev/3@2") == [Path("dev/3"), Path("dev/6")] and FU.plys_of("dev@1+4+6") == [Path("dev/0"), Path("dev/3"), Path("dev/5")]
    # as other modules: a measurement by gsclab.fcgs_without_fm goes through gsclab.fcgs_final's main, its own names of sets too; gsclab.spz_base installs its parts itself
    from gsclab import fcgs_without_fm, spz_base

    monkeypatch.setattr(FN, "plys_of", lambda name: [name])
    assert FU.plys_of("heldout100f@5/10") == ["heldout100f@5/10"]
    monkeypatch.setattr(fcgs_without_fm, "main", lambda argv: FN.main(argv))
    monkeypatch.setattr(fcgs_passes, "answer", TS.answer)
    assert FU.main(["config.yaml", "by=fcgs_without_fm"]) == ["config.yaml", "by=fcgs_without_fm"] and isinstance(fcgs_passes.answer, FU.FusedAnswer)
    told = []
    monkeypatch.setattr(spz_base, "install", lambda cfg: (told.append(cfg), setattr(fcgs_passes, "answer", TS.answer)))
    monkeypatch.setattr(spz_base, "main", lambda argv: (spz_base.install({"mode": "scenes"}), isinstance(fcgs_passes.answer, FU.FusedAnswer))[1])
    assert FU.main(["config.yaml", "by=spz_base"]) is True and told == [{"mode": "scenes"}]


def test_scenes_joined_puts_two_versions_together_openly(tmp_path, monkeypatch, capsys):
    """gsclab.analysis.scenes_joined: a scene comes from the first run that holds it; nothing is written while scenes are missing, when the runs were asked for different things, or when FM's bits or
    the rows of a scene measured twice differ; a line cut by a stop is no scene."""
    from gsclab import fcgs_final
    from gsclab.analysis import scenes_joined as SJ

    def folder(name: str, module: str, scenes: dict, seed: int = 0, cut: bool = False, **over) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "launch.json").write_text(json.dumps({"module": module, "started": "2026-12-28", "wandb": {"url": f"https://w/{name}"},
                                                   "overrides": ["mode=scenes", f"seed={seed}", "memory=R", f"scene_set={name}", "arms=A,A@head=1e-3", "coded=A", "share=0", "checkpoint=c.pt"]}))
        lines = [json.dumps({"key": {"code": module}, "scene": s, "at": "", "record": {**{t: {"rows": rows, "ideal": {"FM": 100.0 * rows + fm, "A": a}, "coded": {"A": a + 1}} for t in SJ.STREAMS},
                                                                                       "gaussians": 2 * rows, "parts": 1, "seconds": 3}}) + "\n" for s, (rows, a, fm) in scenes.items()]
        text = "".join(lines)
        (d / "scenes.jsonl").write_text(text[:-9] if cut else text)
        return d

    plain = folder("plain", "gsclab.fcgs_final", {"s1": (5, 40.0, 0.0), "s2": (6, 50.0, 0.0), "s3": (7, 60.0, 0.0)}, cut=True)
    fused = folder("fused", "gsclab.fcgs_fused", {"s2": (6, 50.5, 0.0), "s3": (7, 61.0, 0.0)})
    monkeypatch.setattr(fcgs_final, "plys_of", lambda name: [Path(f"/x/{s}/point_cloud/iteration_30000/point_cloud.ply") for s in name.split("+")])
    out = tmp_path / "out"
    assert SJ.main([str(out), "s1+s2+s3+s4", str(plain), str(fused)]) == 1 and not out.exists() and "1 of 4 scenes are missing, first s4" in capsys.readouterr().out
    assert SJ.main([str(out), "s1+s2+s3", str(plain), str(fused)]) == 0
    said = capsys.readouterr().out
    assert "s2 (12 Gaussians, 3 and 3 s): FM ideal +0.00000 %, A ideal +1.00000 %, A coded +0.98039 %" in said and "s3 (" not in said
    got = json.loads((out / "results.json").read_text())["fcgs"]
    assert {s: r["geo"]["ideal"]["A"] for s, r in got["scenes"].items()} == {"s1": 40.0, "s2": 50.0, "s3": 61.0} and list(got["scenes"]) == ["s1", "s2", "s3"]
    assert [(j["module"], j["scenes"]) for j in got["joined"]] == [("gsclab.fcgs_final", ["s1", "s2"]), ("gsclab.fcgs_fused", ["s3"])] and got["arms"] == ["A", "A@head=1e-3"] and got["seed"] == 0
    assert SJ.main(["-", "s1", str(plain), str(fused)]) == 0 and "A coded +0.98039 %" in capsys.readouterr().out
    for name, scenes, seed, why in (("other_fm", {"s2": (6, 50.5, 0.1), "s3": (7, 61.0, 0.0)}, 0, "FM's bits differ"), ("other_rows", {"s2": (8, 50.5, 0.0), "s3": (7, 61.0, 0.0)}, 0, "not the same rows"),
                                    ("other_seed", {"s3": (7, 61.0, 0.0)}, 1, "asked for something else")):
        assert SJ.main([str(tmp_path / f"no_{name}"), "s1+s2+s3", str(plain), str(folder(name, "gsclab.fcgs_fused", scenes, seed))]) == 1
        assert why in capsys.readouterr().out and not (tmp_path / f"no_{name}").exists()


def test_fcgs_fused_train_takes_the_training_s_place(monkeypatch):
    """gsclab.fcgs_fused_train: gsclab.fcgs_refined_train's training with passes that ask a compiled function for every reader, once made; the same losses and clipped gradients as the plain passes
    but for the last bits (here the functions are not compiled: only the mixture is the one that can be), and nothing of the ways of measuring among its modules."""
    import torch

    from gsclab import fcgs_combined_reader as CR
    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_memory as EM
    from gsclab import fcgs_fused_kernels as K
    from gsclab import fcgs_fused_train as FT
    from gsclab import fcgs_local, fcgs_passes, fcgs_refined_train

    for module, name in ((CT, "reader_of"), (CT, "Passes"), (fcgs_passes, "answer"), (CR.CombinedReader, "mixture"), (fcgs_local, "steps_of")):
        monkeypatch.setattr(module, name, getattr(module, name))        # (put back at the end)
    monkeypatch.setattr(K, "settle", lambda: None)
    monkeypatch.setattr(CT, "main", lambda argv: argv)
    cfg = {"hidden": 32, "rep": 8, "emb": 4, "heads": 2, "key_dim": 4, "blocks": {"fea": 1, "feq": 1, "geo": 1}}
    batch = {}
    for i, s in enumerate(EM.STREAMS):
        d = _error_memory_rows(s, seed=31 + i)
        f, _ = EM.features(s, d["col"], d["head"], d["comps"], d["ys"], d["x_all"], d["q"], d["found"], d["offsets"], d["kept"])
        batch[s] = {**{k: v[:32] for k, v in EM.pack(f).items()}, "x": d["x"][:32]}
    arms = ("EPAL.att", "VPADL.att+AT")
    made = lambda: {a: {s: fcgs_refined_train.reader_of(a, s, "M", 0, cfg) for s in EM.STREAMS} for a in arms}  # noqa: E731
    plain, fused, asked = made(), made(), []
    want = fcgs_passes.Passes(plain, 32, 16, 1.0, "cpu", False)
    first = want(batch)
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: (asked.append(kw), fn)[1])
    assert FT.main(["config.yaml", "mode=train"]) == ["config.yaml", "mode=train"]
    assert CT.Passes is FT.FusedPasses and CR.CombinedReader.mixture is not K.AS_WRITTEN and CT.reader_of is fcgs_refined_train.reader_of
    from gsclab import spz_base

    monkeypatch.setattr(spz_base, "main", lambda argv: ("spz", CT.Passes, argv))
    assert FT.main(["config.yaml", "by=spz_base"]) == ("spz", FT.FusedPasses, ["config.yaml", "by=spz_base"])
    passes = CT.Passes(fused, 32, 16, 1.0, "cpu", False)
    for _ in range(2):
        assert torch.allclose(passes(batch), first, rtol=1e-4)
    assert asked == [{"fullgraph": True, "dynamic": False}] * len(arms) * len(EM.STREAMS)
    for a in arms:
        for s in EM.STREAMS:
            one, two = (torch.cat([p.grad.flatten() for p in per[a][s].parameters()]).double() for per in (plain, fused))
            assert float(one.norm()) > 0 and float((one - two).norm() / one.norm()) < 1e-3, (a, s)
    text = Path(FT.__file__).read_text() + Path(K.__file__).read_text()
    assert not any(name in text for name in ("fcgs_final", "fcgs_replay", "fcgs_third_stage"))


def test_verified_reads_a_file_again_only_after_it_has_changed(tmp_path, monkeypatch):
    """The held-out files are hashed once; later only a changed size, time or expected hash makes a file be read again, and a wrong file never passes."""
    import hashlib
    import os

    from gsclab import verified as VE

    data, kept = tmp_path / "data", tmp_path / "kept" / "set.json"
    data.mkdir()
    scenes = {}
    for name in "abc":
        body = (name * 100).encode()
        (data / f"{name}.ply").write_bytes(body)
        scenes[name] = {"relative_ply": f"{name}.ply", "ply_bytes": len(body), "ply_sha256": hashlib.sha256(body).hexdigest()}
    manifest = tmp_path / "set_manifest.json"
    manifest.write_text(json.dumps({"scenes": scenes}))
    read = []
    monkeypatch.setattr(VE, "sha256", lambda p: read.append(p.stem) or hashlib.sha256(p.read_bytes()).hexdigest())
    check = lambda **kw: (read.clear(), VE.check(manifest, kept, data=data, **kw), sorted(read))[1:]      # noqa: E731
    assert check() == (0, ["a", "b", "c"])
    assert check() == (0, [])
    os.utime(data / "b.ply", ns=(1, 1))                                      # (touched, the same bytes)
    assert check() == (0, ["b"])
    (data / "c.ply").write_bytes(b"x" * 100)                                 # (the size stays, the bytes do not)
    os.utime(data / "c.ply", ns=(2, 2))
    assert check() == (1, ["c"])
    assert check() == (1, ["c"])                                             # a wrong file is not remembered
    (data / "c.ply").write_bytes(b"c" * 100)
    assert check() == (0, ["c"])
    scenes["a"]["ply_sha256"] = "0" * 64                                     # (another file is expected now)
    manifest.write_text(json.dumps({"scenes": scenes}))
    assert check() == (1, ["a"])
    scenes["a"]["ply_sha256"] = hashlib.sha256(b"a" * 100).hexdigest()
    manifest.write_text(json.dumps({"scenes": scenes}))
    kept.unlink()                                                            # a full verification that passed elsewhere counts for the files that have not changed since
    os.utime(data / "a.ply", ns=(10 ** 9 * 1000, 10 ** 9 * 1000))
    os.utime(data / "b.ply", ns=(10 ** 9 * 3000, 10 ** 9 * 3000))
    os.utime(data / "c.ply", ns=(10 ** 9 * 1000, 10 ** 9 * 1000))
    assert check(passed=2000.0) == (0, ["b"])
    (data / "a.ply").unlink()
    assert check() == (1, [])


def _rapid_case(stream, letters, seed=3):
    """A made-up trained head as gsclab.fcgs_rapid_reader takes it, and a table of 300 rows with places, surroundings, colours and symbols: the first 100 are the scene's earlier part."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from gsclab.fcgs_error_memory import LIVE
    from gsclab.fcgs_refined_reader import RefinedReader

    g, C, M = torch.Generator().manual_seed(seed), len(LIVE[stream]), 300
    r = RefinedReader(stream, "att", False, True, letters, seed=2, past=True, block=1, alone=True, colour=stream == "geo", around=True, local=True, gaps=5, hidden=256 if stream == "feq" else 128)
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.03 * torch.randn(p.shape, generator=g))
    r.bare = True
    unit = lambda: torch.nn.functional.normalize(torch.randn(M, 3, generator=g), dim=1)                                    # noqa: E731
    t = SimpleNamespace(first=100, cum=[0, 40, 80, 140, 200], scale=0.37, pos=5 * torch.randn(M, 3, generator=g).double(), size=torch.randn(M, 6, generator=g), normal=unit(),
                        along=unit(), symbols=torch.randint(-6, 7, (M, C), generator=g).to(torch.int16), colours=(20 * torch.randn(M, 48, generator=g)).half(),
                        lay=torch.randn(M, 24, generator=g).half())
    t.near = lambda rows, before: np.stack([(lambda d: np.argsort(d, kind="stable")[:64])(((t.pos[: before] - t.pos[i]) ** 2).sum(1).numpy()) for i in rows])
    return r.requires_grad_(False), t, g


def _rapid_features(stream, t, rows, ids, stage, bare, m, ls, lw, y):
    """The features of `rows` of `_rapid_case`'s table by the project's own functions, their candidates `ids` (looked at for a row without candidates too: `bare`), and the rows' colours."""
    import torch

    from gsclab.fcgs_colours import SCALE
    from gsclab.fcgs_combined_reader import covered
    from gsclab.fcgs_error_memory import TOP
    from gsclab.fcgs_error_train import rounded
    from gsclab.fcgs_memory import distance_features

    n, C = m.shape[:2]
    inside = ids - t.first
    gap = torch.where(inside < 0, 3, stage - (inside[..., None] >= torch.tensor(t.cum[1:4])).sum(-1) - 1)
    gap[(inside >= 0) & (gap < 0)] = 4
    away = (t.pos[ids] - t.pos[rows][:, None]) * t.scale
    d = distance_features((away ** 2).sum(-1).float(), away.float(), torch.ones(n, dtype=torch.bool))
    along = lambda a, b: (a * b).sum(-1) ** 2                                                                              # noqa: E731
    w = (t.pos[ids] - t.pos[rows][:, None]).float()
    far = (w ** 2).sum(-1).clamp_min(1e-30)
    apart = torch.cat([(t.size[rows][:, None] - t.size[ids]).clamp(-4, 4), torch.stack([along(t.normal[rows][:, None], t.normal[ids]), along(t.along[rows][:, None], t.along[ids]),
                                                                                        along(w, t.normal[rows][:, None]) / far, along(w, t.normal[ids]) / far], -1).clamp(0, 1)], -1)
    stats = torch.zeros(n, 7)
    stats[:, 2], stats[torch.arange(n), 3 + (stage - 1) % 4] = d["log_d2_1"] / 10, 1.0
    f = {"m": m, "ls": ls, "lw": lw, "y": y, "A": torch.zeros(n, C), "h": torch.ones(n, C), "v": t.symbols[ids], "e": torch.zeros(n, 64, C), "lk": torch.zeros(n, 64, C), "logd": d["logd"],
         "offsets": d["offsets"], "gap": gap, "stage": torch.zeros(n), "top": torch.arange(TOP).expand(n, y.shape[1], TOP), "lw_all": torch.zeros(n, y.shape[1], 64),
         "logw": torch.zeros(n, y.shape[1], TOP), "stats": stats[:, None].expand(n, y.shape[1], 7), "lay": t.lay[rows], "apart": apart, "bare": torch.full((n,), float(bare))}
    scale, hue = torch.tensor(SCALE), torch.zeros(n, 48)
    if stream == "geo":
        c, hue = t.colours.float(), (t.colours[rows].float() / scale).clamp(-3, 3).half().float()
        off = (((c[rows][:, None] - c[ids]) / scale) ** 2).clamp(max=36)
        f.update(hue=hue, like=torch.stack([off[..., k].mean(-1) for k in (slice(0, 3), slice(3, 12), slice(12, 27), slice(27, 48))], -1))
    f = rounded(f)
    if bare:
        f = {**covered(f), "bare": f["bare"]}
        f["stats"] = torch.zeros_like(f["stats"])
    return f, hue


@pytest.mark.parametrize("stream,letters,stage", [("fea", "AT", 2), ("feq", "AT", 1), ("geo", "AT", 3), ("geo", "", 2), ("feq", "T", 0), ("geo", "AT", None)])
def test_fcgs_rapid_reader_answers_as_the_trained_head(stream, letters, stage):
    """gsclab.fcgs_rapid_reader's kernels, on the CPU, against the trained head on whole rows (gsclab.fcgs_refined_reader): from the places of the candidates to every channel's mixture and the
    cumulative probabilities of its levels, for rows of any stage and for rows without candidates (stage None); the rows beyond the file's end do no harm; what the coder writes from the tables
    a reader that knows the symbols of the channels before only gets back."""
    import numpy as np
    import torch

    from gsclab import fcgs_rapid_reader as RR
    from gsclab import fcgs_third_stage as TS
    from gsclab.fcgs_memory import content_value

    r, t, g = _rapid_case(stream, letters)
    C, F, n, cap, bare = r.C, 3 if stream == "geo" else 4, 40, 64, stage is None
    first = t.first + t.cum[stage or 0]
    rows = torch.arange(first, first + n)
    ids = torch.from_numpy(t.near(rows, first)) if not bare else torch.zeros(n, 64, dtype=torch.int64)
    x = torch.randint(-6, 7, (n, C), generator=g).float()
    m, ls = 3 * torch.randn(n, C, F, generator=g), 0.7 * torch.randn(n, C, F, generator=g)
    lw = torch.log_softmax(torch.randn(n, C, F, generator=g), -1)
    y = content_value(3 * torch.randn(n, len(r.col.here), 512, generator=g)).float()

    f, hue = _rapid_features(stream, t, rows, ids, stage or 0, bare, m, ls, lw, y)
    whole = r(f, x)
    third = r.moved(TS.middle(*TS.edges_of(x, *whole))) if "T" in letters else None

    packed = RR.Packed(r)
    lo, hi = x.amin(0).int(), x.amax(0).int()

    def through(side) -> torch.Tensor:
        a = RR.Asked(packed, n + 8, F, cap=cap, lanes=32)
        more = lambda v, by=float("nan"): torch.cat([v, torch.full((8, *v.shape[1:]), by, dtype=v.dtype)])                 # noqa: E731
        a.ctl[:8] = torch.tensor([n, int(bare), t.first, *t.cum[1:4], stage or 0, 0])
        a.ctl[8: 8 + C], a.ctl[8 + C:] = lo, hi - lo + 1
        a.show(torch.tensor([t.scale], dtype=torch.float64), more(ids.int().contiguous(), -7), more(rows.int(), -7), torch.arange(len(t.pos), dtype=torch.int32), t.pos.float(), t.size, t.normal,
               t.along, t.symbols, t.colours.view(torch.int16))
        a.start(more(t.lay[rows].float()), more(hue))
        for j, (c0, dc, count, t0, t1) in enumerate(packed.groups):
            here = slice(c0, c0 + dc * count, dc)
            a.group(j, *(more(v[:, here]) for v in (m, ls, lw, )), more(y[:, j]))
            for k in range(t0, t1):
                c = packed.order[k]
                a.channel(k)
                mix = a.mix[:n].view(n, 3, -1)
                got = mix[:, 0], 1 / (mix[:, 1] * 2 ** 0.5), mix[:, 2]
                assert all(torch.allclose(u, v[:, c], rtol=3e-3, atol=3e-3) for u, v in zip(got, whole)), (j, k, [float((u - v[:, c]).abs().max()) for u, v in zip(got, whole)])
                levels = int(a.ctl[8 + C + c])
                edges = lo[c] + torch.arange(1, levels) - 0.5
                cdf = before = (whole[2][:, c, :, None] * 0.5 * torch.erfc((whole[0][:, c, :, None] - edges) / (whole[1][:, c, :, None] * 2 ** 0.5))).sum(1)
                if third:
                    cdf = TS.warped(cdf.clamp(0, 1), third[0][:, c: c + 1], third[1][:, c: c + 1])
                table = a.table[:n, : levels + 1]
                assert (table[:, 0] == 0).all() and (table[:, -1] == 1 << RR.BITS).all() and (table.diff(dim=1) >= 1).all()
                sure = ((before - 0.5).abs() < 0.4999).float()          # (the third stage may stretch the last bit of a probability next to 0 or 1 to a percent)
                assert ((table[:, 1:-1] / 2 ** RR.BITS - cdf).abs() < 3e-3 * sure + 0.03 * (1 - sure)).all()
                side(a, c, k)
                a.take(k)
        assert torch.equal(a.X[:n], x)
        return a

    start, width = (torch.zeros(C, n + 8, dtype=torch.int32) for _ in range(2))
    truth = torch.cat([x, torch.zeros(8, C)]).int().contiguous()
    a = through(lambda a, c, k: a.run("codes", 1, a.ctl, a.fix, truth, a.table, a.value, start, width, c, n + 8))
    blocks = [c for c in packed.order if hi[c] > lo[c]]
    words, at, state = torch.zeros(C * n + 1, dtype=torch.int32), torch.tensor([C * n]), torch.full((32,), 1 << 31)
    a.run("pack", 1, start, width, torch.tensor([c * (n + 8) for c in blocks]), torch.full((len(blocks),), n, dtype=torch.int32), state, words, at, len(blocks))
    ideal = sum(float((RR.BITS - np.log2(width[c, :n].numpy())).sum()) for c in blocks)
    assert abs(32 * (C * n - int(at)) + 32 * 32 - ideal) < 32 * 32 + 64
    stream_, place = words[int(at):].contiguous(), torch.zeros(1, dtype=torch.int32)
    through(lambda a, c, k: a.run("lanes", 1, a.ctl, a.fix, a.table, stream_, state, place, a.value, c, cap + 1, len(stream_) - 1))
    assert int(place) == C * n - int(at) and (state == 1 << 31).all()


@pytest.mark.parametrize("bank", [0, 40, 300])
def test_fcgs_rapid_near_finds_the_nearest_rows_decoded_before(bank):
    """gsclab.fcgs_rapid_near.Finder against all distances, for points on a grid (many in one place, many equal distances) and off it: of a sub-stage the rows before it, of the earlier parts all;
    sources of fewer than 64 rows are left out; of equal distances the part's row first, then the lower one."""
    import torch

    from gsclab import fcgs_rapid_near as RN

    g = torch.Generator().manual_seed(4)
    spots = lambda n: torch.randint(0, 9, (n, 3), generator=g).float() / 8                                               # noqa: E731
    xyz, earlier = spots(700), spots(bank) if bank else None
    xyz[::3] += torch.round(300 * torch.randn(len(xyz[::3]), 3, generator=g)) / 1024
    starts, run = [0, 50, 64, 200, 650], RN.program("cpu")
    f = RN.Finder(run, xyz, starts, earlier)
    for u, a in enumerate(starts):
        b, got = (starts + [700])[u + 1], f.ids(u)
        assert f.sub_stage(b - 1) == u and f.some(b - 1) == (got is not None) == (a >= 64 or bank >= 64)
        if got is None:
            continue
        own, other = xyz[: a if a >= 64 else 0], earlier if bank >= 64 else xyz[:0]
        names = torch.cat([bank + torch.arange(len(own)), torch.arange(len(other))])
        d = ((xyz[a:b, None].double() - torch.cat([own, other]).double()) ** 2).sum(-1)
        assert torch.equal(got.long(), names[torch.sort(d, dim=1, stable=True).indices[:, :64]]), u


def test_fcgs_rapid_near_in_a_large_cloud():
    """The same for clouds of uneven density: trees of many leaves, questions that stand far from their neighbours on the curve; by the distances as the kernel adds them up (32 bits, fused steps)."""
    import torch

    from gsclab import fcgs_rapid_near as RN

    g = torch.Generator().manual_seed(6)
    cloud = lambda n: torch.randn(n, 3, generator=g) * torch.exp(1.5 * torch.randn(n, 1, generator=g)) + 4 * torch.randint(0, 3, (n, 3), generator=g)    # noqa: E731
    xyz, earlier = cloud(5000).float(), cloud(9000).float()
    f = RN.Finder(RN.program("cpu"), xyz, [0, 64, 1200, 4900], earlier)
    for u, (a, b) in enumerate(((0, 64), (64, 1200), (1200, 4900), (4900, 5000))):
        at = torch.arange(a, b)[:: 7]
        pool, names = torch.cat([xyz[:a] if a >= 64 else xyz[:0], earlier]), torch.cat([9000 + torch.arange(a if a >= 64 else 0), torch.arange(9000)])
        step, d = (xyz[at][:, None] - pool).double(), torch.zeros(len(at), len(pool))
        for i in range(3):
            d = (step[..., i] ** 2 + d.double()).float()
        assert torch.equal(f.ids(u)[at - a].long(), names[torch.sort(d, dim=1, stable=True).indices[:, :64]]), u


@pytest.mark.parametrize("n", [10, 900])
def test_fcgs_rapid_near_tells_how_the_positions_lie(n):
    """gsclab.fcgs_rapid_near.around gives gsclab.fcgs_sites.sites' numbers, for a part of fewer than 17 rows too."""
    import torch

    from gsclab import fcgs_rapid_near as RN
    from gsclab.fcgs_sites import sites

    g = torch.Generator().manual_seed(5)
    xyz = torch.randn(n, 3, generator=g) * torch.tensor([3.0, 1.0, 0.2])
    xyz[: n // 3] *= 0.05
    xyz[1] = xyz[0]                                                     # (two in one place)
    got, want = RN.around(RN.program("cpu"), xyz), sites(xyz.double().numpy())
    assert torch.allclose(got["size"], want["size"], atol=1e-5) and torch.allclose(got["own"].float(), want["own"].float(), atol=6e-3)
    assert got["own"].dtype == want["own"].dtype and all((got[k] * want[k]).sum(1).abs().min() > 0.9999 for k in ("normal", "main"))


def _fcgs_like(stream, seed=1):
    """Networks shaped as FCGS's for a stream (FCGS_model.py needs the card for its own), FM's fourth component, a file's inputs: (model, extra, steps, contexts, hyperpriors)."""
    from types import SimpleNamespace

    import torch
    from torch import nn

    from gsclab.fcgs_dict import SIZES, Extra

    torch.manual_seed(seed)
    ctx, hyper, channels = SIZES[stream]
    net = lambda *w: nn.Sequential(*[m for a, b in zip(w, w[1:]) for m in (nn.Linear(a, b), nn.LeakyReLU())][:-1])        # noqa: E731

    class Channels(nn.Module):                                          # (Channel_CTX_fea and Channel_CTX_feq)
        def __init__(self, width, groups):
            super().__init__()
            self.width = width
            self.mean_d0, self.scale_d0, self.prob_d0 = (nn.Parameter(torch.randn(1, width)) for _ in range(3))
            for j in range(groups - 1):
                setattr(self, f"MLP_d{j}", net(width * (j + 1), 3 * width, 3 * width, 3 * width))

        def forward(self, x):
            d = x.split(self.width, 1) if stream == "fea" else [x[:, i::3] for i in range(3)]
            out = [[v.repeat(len(x), 1) for v in (self.mean_d0, self.scale_d0, self.prob_d0)]]
            out += [getattr(self, f"MLP_d{j}")(torch.cat(d[: j + 1], 1)).chunk(3, 1) for j in range(len(d) - 1)]
            return tuple(torch.cat(v, 1) if stream == "fea" else torch.stack(v, -1).view(len(x), -1) for v in zip(*out))

    model = SimpleNamespace(**{f"{a}_{s}{b}": None for s in ("fea", "feq", "geo") for a, b in (("context_analyzer", ""), ("Decoder", "_hyp"))})
    setattr(model, f"context_analyzer_{stream}", net(ctx, 24, 20, 3 * channels))
    setattr(model, f"Decoder_{stream}_hyp", net(hyper, 16, 24, 3 * channels))
    if stream != "geo":
        setattr(model, f"{stream}_channel_ctx", Channels(*((64, 4) if stream == "fea" else (16, 3))))
    extra = Extra(stream, "mlp")
    with torch.no_grad():
        for p in extra.parameters():
            p.add_(0.05 * torch.randn(p.shape))
    q = torch.ones(channels) if stream == "fea" else 0.02 + 0.1 * torch.rand(channels)
    return model, extra.requires_grad_(False), q, (ctx, hyper)


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_rapid_prior_is_fms_mixture_on_the_channels_that_move(stream):
    """gsclab.fcgs_rapid_prior.Prior, group by group and without a look at the groups to come, against fcgs_memory_train.base_components and fcgs_error_memory.in_steps on whole rows."""
    import torch

    from gsclab.fcgs_error_memory import Columns, in_steps
    from gsclab.fcgs_memory import content_value
    from gsclab.fcgs_memory_train import base_components
    from gsclab.fcgs_rapid_prior import Prior

    model, extra, q, sizes = _fcgs_like(stream)
    n, col = 30, Columns(stream)
    C = len(col.live)
    ctx, hyper = (torch.randn(n, k) for k in sizes)
    x, known = torch.randint(-5, 6, (n, C)).float(), torch.zeros(n, len(q))
    known[:, col.live] = x * q[col.live]
    with torch.no_grad():
        comps, ys = base_components(model, extra, stream, {"ctx": ctx, "hyper": hyper, "x": known, "q": q.expand(n, -1)})
        whole = in_steps(comps, q, col.live)
        prior = Prior(model, extra, stream, q)
        prior.start(ctx, hyper)
        for j, here in enumerate(col.here):
            sofar = torch.where(col.group < j, x, 1000 * torch.randn(n, C))
            *got, y = prior.group(j, sofar)
            assert all(torch.allclose(a, b[:, here], rtol=1e-4, atol=1e-4) for a, b in zip(got, whole)), j
            assert torch.allclose(y, content_value(ys[j]).float(), rtol=2e-3, atol=2e-3), j


@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_rapid_passes_write_and_read_a_part(stream, monkeypatch):
    """gsclab.fcgs_rapid on the CPU: the sides' symbols (a mask, channels that share a table) and two files of a stream go through the writer and come back from the reader, symbols beyond the
    tables' levels among them; the writer's share of the bits adds up to the lanes' bytes."""
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_rapid as RA

    monkeypatch.setattr(RA, "FILE", 64)
    monkeypatch.setattr(RA, "CAP", 8)                                   # (the tables have room for more: only the choice of the windows sees this one)
    monkeypatch.setattr(RA.Reading, "channel", lambda self, a, t: a.run("lanes", 1, a.ctl, a.fix, a.table, self.words, self.state, self.at, a.value, a.p.order[t], a.cap + 1, self.most))
    r, t, g = _rapid_case(stream, "AT")
    model, extra, q, sizes = _fcgs_like(stream)
    run = RA.Pass(model, extra, r, stream, q, False, None)
    a, C = run.asked, r.C
    x = torch.randint(-3, 4, (100, C), generator=g).int()
    x[5, 1], x[70, 0], x[99, C - 1] = 40, -33, 9
    files = [(0, 64), (64, 100)]
    lows, levels = RA.Rapid.windows(x, files)
    fixes = RA.Rapid.outside(x, files, lows, levels)
    assert levels.max() <= 8 and len(fixes) == 3
    inputs = [torch.randn(100, k, generator=g) for k in (*sizes, 24, 48)]
    ids = [None, torch.from_numpy(t.near(torch.arange(164, 200), 164)).int()]
    mask, side_x, table = torch.rand(700, generator=g) < 0.2, torch.randint(4, 9, (700,), generator=g), RA.whole(torch.tensor([0.0, 0.1, 0.15, 0.6, 0.7, 0.9]))

    def through(side) -> tuple:
        out, got = [], []
        for k, (b, e) in enumerate(files):
            n = e - b
            ctl = [n, int(ids[k] is None), t.first, 64, 64, 64, k, 0, *lows[k].tolist(), *levels[k].tolist()]
            a.ctl.copy_(torch.tensor(ctl))
            for into, v in zip((run.ctx, run.hyper, run.lay, run.hue), inputs):
                into[:n].copy_(v[b:e])
            here = fixes[(fixes[:, 0] >= b) & (fixes[:, 0] < e)]
            for row, c, v in here:
                a.fix[row - b, c] = int(v)
            a.show(torch.tensor([t.scale], dtype=torch.float64), a.none if ids[k] is None else ids[k].contiguous(), torch.arange(t.first + b, t.first + e, dtype=torch.int32),
                   torch.arange(len(t.pos), dtype=torch.int32), t.pos.float(), t.size, t.normal, t.along, t.symbols, t.colours.view(torch.int16))
            side.file(a, b, e)
            run.run(side)
            got.append(a.X[:n].clone())
            side.filed(a, n, levels[k])
            a.fix.zero_()
        return torch.cat(got), out

    with torch.no_grad():
        w = RA.Writing("cpu")
        w.truth = {stream: x}
        w.open("mask")
        w.block(a, RA.mask_table(209715, "cpu"), mask.int(), 0)
        w.open("side")
        w.block(a, table, side_x, 4)
        w.open(stream)
        assert torch.equal(through(w)[0], x.float())
        data = w.bytes(a)
        beyond = len(data) - sum(w.share.values())                      # (a lane's last state: 8 bytes, of which up to 4 are symbols)
        assert 4 * 512 - 1 < beyond < 8 * 512 + 0.01 * len(data) and set(w.share) == {"mask", "side", stream}
        read = RA.Reading(1 << 16, "cpu")
        read.load(data)
        assert torch.equal(read.block(a, RA.mask_table(209715, "cpu"), 700, 0), mask.float()) and torch.equal(read.block(a, table, 700, 4), side_x.float())
        assert torch.equal(through(read)[0], x.float())
        read.done()


@pytest.mark.parametrize("replay", [0, 2])
@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_rapid_learner_learns_as_the_replaying_reader(stream, replay, monkeypatch):
    """gsclab.fcgs_rapid_learning, on the CPU, beside gsclab.fcgs_replay's reader that is shown the same rows by the project's own functions: three files (the first without candidates, the last not
    full), steps that get fewer (`thin`) and more on rows that are drawn again (`replay`, from the card), the running mean, FM's output networks learning too (for geo not). Before every file both give the same mixtures, after it both have moved the same way.
    (Adam's first steps are as long for a number whose slope is all but zero as for the others, so a last bit moves some of them the other way: what is asked is small beside what was learnt, or not
    more than a third learner parts from the first whose rows are the same but for their last bits.) The rows that are drawn again are the same ones in both."""
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_rapid as RA
    from gsclab import fcgs_replay
    from gsclab.fcgs_error_memory import in_steps
    from gsclab.fcgs_memory import content_value
    from gsclab.fcgs_memory_train import base_components

    monkeypatch.setattr(RA, "FILE", 64)
    r, t, g = _rapid_case(stream, "AT")
    model, extra, q, sizes = _fcgs_like(stream)
    learn = {"head": 3e-4, **({"fm": 3e-4} if stream != "geo" else {}), "ramp": 2.0, "mean": 1.0, "thin": 32.0, **({"replay": float(replay)} if replay else {})}             # (FM's networks may stay as they are)
    plain, quick, shaken = (fcgs_replay.ReplayingReader(r, learn, 64, 10.0, 1.0, step=32, rows=16, heads_out=extra.heads_out) for _ in range(3))
    run = RA.Pass(model, extra, quick, stream, q, False, None)
    a, C, live, start = run.asked, r.C, r.col.live, {k: v.clone() for k, v in plain.state_dict().items()}
    files, t.cum = [(0, 64), (64, 128), (128, 160)], [0, 64, 128, 160, 200]
    x = torch.randint(-3, 4, (160, C), generator=g).float()
    t.symbols[t.first: t.first + 160] = x.short()
    ctx, hyper = (torch.randn(160, k, generator=g) for k in sizes)
    plain.begin_stream(0, q[live])
    shaken.begin_stream(0, q[live])
    bits = torch.Generator().manual_seed(5)
    run.learner.begin(0)
    for k, (b, e) in enumerate(files):
        n, rows = e - b, torch.arange(b, e) + t.first
        ids = torch.from_numpy(t.near(rows, t.first + b)) if k else torch.zeros(n, 64, dtype=torch.int64)
        known = torch.zeros(n, len(q))
        known[:, live] = x[b:e] * q[live]
        with torch.no_grad():
            comps, ys = base_components(model, extra, stream, {"ctx": ctx[b:e], "hyper": hyper[b:e], "x": known, "q": q.expand(n, -1)})
            f, hue = _rapid_features(stream, t, rows, ids, k, k == 0, *in_steps(comps, q, live), torch.stack([content_value(y) for y in ys], 1).float())
            whole, untaught, near = plain(f, x[b:e]), r(f, x[b:e]), shaken(f, x[b:e])
        a.ctl.copy_(torch.tensor([n, int(k == 0), t.first, *t.cum[1:4], k, 0, *[-3] * C, *[7] * C]))
        for into, v in zip((run.ctx, run.hyper, run.lay, run.hue), (ctx[b:e], hyper[b:e], t.lay[rows].float(), hue)):
            into[:n].copy_(v)
        here = a.none if k == 0 else ids.int().contiguous()
        a.show(torch.tensor([t.scale], dtype=torch.float64), here, rows.int(), torch.arange(len(t.pos), dtype=torch.int32), t.pos.float(), t.size, t.normal, t.along, t.symbols,
               t.colours.view(torch.int16))
        mixtures = {}

        def told(asked, turn):
            c = asked.p.order[turn]
            mixtures[c] = asked.mix[:n].view(n, 3, -1).clone()
            asked.value[:n] = x[b:e, c]

        with torch.no_grad():
            run.run(SimpleNamespace(kind="toy", channel=told))
        got = torch.stack([mixtures[c] for c in range(C)], 1)
        for i, (u, want, had, other) in enumerate(zip((got[:, :, 0], 1 / (got[:, :, 1] * 2 ** 0.5), got[:, :, 2]), whole, untaught, near)):
            off, learnt, last_bits = (float((v - want).abs().mean() / want.abs().mean()) for v in (u, had, other))
            assert off < 1e-4 + max(0.1 * learnt, last_bits if replay else 0.0) and (learnt > 1e-3) == (k > 0), (k, i, off, learnt, last_bits)
        plain.follow(f, x[b:e], b, 160)
        shaken.follow({key: v * (1 + 1e-7 * torch.randn(v.shape, generator=bits)) if key in ("m", "ls", "lw", "logd") else v for key, v in f.items()}, x[b:e], b, 160)
        run.learner.file(n, None if k == 0 else here, t.symbols, run.lay, run.hue if stream == "geo" else None)
        assert plain.steps == quick.steps == [2, 3, 3][k] * (1 + replay)                                                 # (a step for the first 32 rows, then one for every e-fold of them)
        if replay:
            for store in (plain.known, quick.known):
                store.gen.manual_seed(9)
            (fa, xa), (fb, xb) = (one.known.draw(32, x.device) for one in (plain, quick))
            assert torch.equal(xa, xb) and torch.equal(fa["bare"], fb["bare"]) and set(fa) == set(fb) and not (k and bool(fa["bare"].all()))
            for key in ("m", "ls", "lw", "y", "logd", "offsets", "gap", "lay", "apart", "v", *(("like", "hue") if stream == "geo" else ())):                     # (the others are not read by a head of symbols)
                seen = fa["bare"] < 0.5 if key == "v" else slice(None)
                off = (fa[key][seen].float() - fb[key][seen].float()).abs()
                assert off.numel() == 0 or float(off.max()) <= 1e-3 * (1 + float(fa[key].float().abs().max())), (k, key, float(off.max()))
        both = [torch.cat([(v - start[key]).flatten() for key, v in one.state_dict().items()]) for one in (plain, quick)]
        assert float(both[0].norm()) > 0 and float(torch.dot(*both) / both[0].norm() / both[1].norm()) > 0.97, k


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("stream", ["fea", "feq", "geo"])
def test_fcgs_rapid_codes_with_fm_s_mixture_alone(stream, own):
    """gsclab.fcgs_rapid without a head: the tables are those of FM's mixture (`own`: with its fourth component, else FCGS's released three) as the project's own functions have it, and what the writer
    takes from them the reader gives back."""
    import torch

    from gsclab import fcgs_rapid as RA
    from gsclab.fcgs_dict import fcgs_components
    from gsclab.fcgs_error_memory import LIVE, in_steps

    model, extra, q, sizes = _fcgs_like(stream)
    live, n, g = torch.tensor(LIVE[stream]), 50, torch.Generator().manual_seed(0)
    run = RA.Pass(model, extra if own else None, None, stream, q, False, None)
    a, C, tables = run.asked, len(live), {}
    x = torch.randint(-3, 4, (n, C), generator=g).int()
    lows, levels = RA.Rapid.windows(x, [(0, n)])
    run.ctx[:n], run.hyper[:n] = (torch.randn(n, k, generator=g) for k in sizes)
    a.ctl.copy_(torch.tensor([n, 1, 0, n, n, n, 0, 0, *lows[0].tolist(), *levels[0].tolist()]))
    channel = a.channel

    def kept(t: int) -> None:
        channel(t)
        tables[a.p.order[t]] = a.table[:n].clone()

    a.channel = kept
    with torch.no_grad():
        w = RA.Writing("cpu")
        w.truth = {stream: x}
        w.open(stream)
        w.file(a, 0, n)
        run.run(w)
        w.filed(a, n, levels[0])
        read = RA.Reading(1 << 16, "cpu")
        read.load(w.bytes(a))
        a.X.zero_()
        run.run(read)
        read.done()
        assert torch.equal(a.X[:n], x.float()) and sorted(a.p.order) == list(range(C))
        known = torch.zeros(n, len(q))
        known[:, live] = x * q[live]
        r = {"ctx": run.ctx[:n], "hyper": run.hyper[:n], "x": known, "q": q.expand(n, -1)}
        m, ls, lw = (v.double() for v in in_steps(fcgs_components(model, stream, r) + ([extra(r)] if own else []), q, live))
        for c in range(C):
            edge = (torch.arange(levels[0, c] + 1) + lows[0, c] - 0.5)[None, :, None]
            cdf = (0.5 * lw[:, c, None].exp() * torch.special.erfc((m[:, c, None] - edge) / (ls[:, c, None].exp() * 2 ** 0.5))).sum(-1)
            assert (tables[c][:, : levels[0, c] + 1] - torch.stack([RA.whole(row) for row in cdf])).abs().max() < 1e-4 * 2 ** RA.BITS


def test_fcgs_rapid_file_adds_up():
    """gsclab.fcgs_rapid's container and its lists of single symbols: what goes in comes out, and the ledger's entries are the file's bytes."""
    import numpy as np

    from gsclab import fcgs_rapid as RA

    out, rows = bytearray(b"x"), np.array([[3, 200, -1], [3, 239, 4], [900_000, 0, -300]])
    RA.put_list(out, *rows.T)
    RA.put_list(out, *np.zeros((0, 3), dtype=np.int64).T)
    got, pos = RA.get_list(bytes(out), 1)
    none, end = RA.get_list(bytes(out), pos)
    assert np.array_equal(got, rows) and none.shape == (0, 3) and end == len(out)
    parts = [{k: bytes([i + j]) * (200 * i + j) for j, k in enumerate(RA.SECTIONS)} for i in range(2)]
    data = RA.pack("E092:R.VPADKGL.att+AT", b"12345678", 0.0016, parts)
    c = RA.unpack(data)
    assert (c["arm"], c["model_id"], c["lam"], c["parts"]) == ("E092:R.VPADKGL.att+AT", b"12345678", 0.0016, parts)
    assert c["ledger"]["total"] == len(data) == sum(v for k, v in c["ledger"].items() if k != "total")


def _restorer_scene(n, seed, device="cpu", kind="near"):
    """A made-up decoded scene (gsclab.fcgs_restorer.Decoded): colours that go smoothly over the places, the fea path's rows without what they are above degree 0, all of them a little too small; and a
    network for two rates, of which the scene is of the second."""
    import torch

    from gsclab import fcgs_restorer as R
    from gsclab.fcgs_rapid_near import program

    gen = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=gen)
    own = torch.sin(pos @ torch.randn(3, 48, generator=gen) * 2 + torch.rand(48, generator=gen))
    geo = torch.cat([torch.randn(n, 1, generator=gen), torch.randn(n, 3, generator=gen) * 0.3 - 4, torch.randn(n, 4, generator=gen)], 1)
    fea = torch.rand(n, generator=gen) < 0.6
    dec = torch.where(fea[:, None], torch.cat([own[:, :3], torch.zeros(n, 45)], 1), own)
    s = object.__new__(R.Decoded)
    larger = geo + torch.tensor([0, 0.1, 0.1, 0.1, 0, 0, 0, 0])
    s.pos, s.geo, s.own_geo, s.fea, s.own, s.dec, s.rate = *(v.to(device) for v in (pos, geo, larger, fea, own.half(), dec.half())), 1
    run = program(device)
    s.near = torch.cat([R.nearest(run, s.pos, v) for v in (torch.arange(n, device=device), (~s.fea).nonzero()[:, 0])], 1)
    units = {"mean": torch.cat([dec, geo], 1).mean(0), "std": torch.cat([dec, geo], 1).std(0), "error": torch.stack([(own - dec)[fea].pow(2).mean(0).sqrt() + 1e-3, torch.full((48,), 1e-3)]), "shape": torch.full((2, 8), 0.1),
             "step": torch.tensor(0.01)}
    units = {k: torch.stack([v * (1 if k != "step" else 0.5), v]) for k, v in units.items()}
    return s, (R.Numbers(units, kind) if kind in R.UNTAUGHT else R.Restorer(units, kind.rstrip("+"), width=64, skip=kind.endswith("+"))).to(device)                 # (near+: with `skip`)


def test_fcgs_restorer_nearest_matches_brute_force():
    import torch

    from gsclab.fcgs_rapid_near import program
    from gsclab.fcgs_restorer import nearest

    gen = torch.Generator().manual_seed(3)
    xyz = torch.randn(3000, 3, generator=gen)
    far = torch.cdist(xyz.double(), xyz.double())
    far.fill_diagonal_(float("inf"))
    for among in (torch.arange(3000), torch.randperm(3000, generator=gen)[:700].sort().values):
        got = nearest(program("cpu"), xyz, among, 32).long()
        assert not (got == torch.arange(3000)[:, None]).any()
        want = far[:, among].topk(32, largest=False).values
        assert torch.allclose(far.gather(1, got), want, atol=1e-6)
        assert torch.isin(got, among).all()
    few = nearest(program("cpu"), xyz, torch.tensor([5, 9]), 32).long()     # (fewer than asked for: they stand again, and never the row itself unless nothing else is there)
    assert torch.isin(few, torch.tensor([5, 9])).all() and (few[7].unique() == torch.tensor([5, 9])).all()


@pytest.mark.parametrize("kind", ["own", "dict", "near", "random", "deep", "pooled"])
def test_fcgs_restorer_untaught_corrects_nothing_and_the_feq_path_stays_inside_its_step(kind):
    import copy

    import torch

    from gsclab import fcgs_restorer as R

    s, net = _restorer_scene(800, 1, kind=kind)
    assert not s.all(net).any()
    with torch.no_grad():
        torch.manual_seed(0)
        net.last[-1].weight.normal_(0, 5)
        got = s.all(net).float()
        assert got[s.fea].abs().max() > 0.1 and 0 < got[~s.fea, :48].abs().max() <= 0.5 * 0.01 * 1.001 and not got[:, 48:].any()
        net.form.weight.normal_(0, 1)
        colours, got = got[:, :48], s.all(net).float()
        assert (got[:, :48] - colours).abs().max() < 2e-3 or kind == "random"
        assert got[:, 48:].abs().max() > 0.01
    loud = copy.deepcopy(net)
    with torch.no_grad():
        loud.last[-1].weight *= 30
    for s.rate, step in ((0, 0.005), (1, 0.01)):                            # (each rate has a step of its own)
        assert 0.45 * step < s.all(loud).float()[~s.fea, :48].abs().max() <= 0.5 * step * 1.001
    some = torch.randperm(800)[:300]                                        # (some rows alone: the same numbers, the others 0)
    part = s.all(net, some).float()
    assert not part[torch.isin(torch.arange(800), some, invert=True)].any()
    assert (part[some] - got[some]).abs().max() < 2e-3 or kind == "random"
    again = R.made({"nets": {kind: net.state_dict()}, "width": 64}, kind, "cpu")
    assert (s.all(again).float() - got).abs().max() < 2e-3 or kind == "random"


def test_fcgs_restorer_harmonics_are_3dgs_s():
    import importlib.util

    import torch

    from gsclab.fcgs_restorer import harmonics
    from gsclab.paths import ROOT

    spec = importlib.util.spec_from_file_location("sh_utils_of_fcgs", ROOT / "third_party" / "FCGS" / "utils" / "sh_utils.py")
    theirs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(theirs)
    gen = torch.Generator().manual_seed(0)
    way, sh = torch.nn.functional.normalize(torch.randn(500, 3, generator=gen), dim=-1), torch.randn(500, 16, 3, generator=gen)
    assert torch.allclose(torch.einsum("nk,nkc->nc", harmonics(way), sh), theirs.eval_sh(3, sh.transpose(1, 2), way), atol=1e-5)


def test_fcgs_restorer_varied_scene_is_the_same_scene_in_a_mirror_and_in_other_colours():
    import numpy as np
    import torch

    from gsclab import fcgs_render as fr
    from gsclab.fcgs_restorer import harmonics, varied

    def shape(fea):                                                     # the ellipsoids' matrices
        w, x, y, z = torch.nn.functional.normalize(fea[:, 52:56], dim=1).unbind(1)
        R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x),
                         1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
        return R @ torch.diag_embed(torch.exp(2 * fea[:, 49:52])) @ R.transpose(1, 2)

    gen = torch.Generator().manual_seed(3)
    xyz, fea = torch.randn(200, 3, generator=gen).double(), torch.randn(200, 56, generator=gen).double() * 0.5
    turned = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    view, flips, orders = fr.View("a", None, turned, np.array([0.3, -0.2, 4.0]), 0.9, 0.7, 64, 48), set(), set()
    way = torch.nn.functional.normalize(torch.randn(200, 40, 3, generator=gen).double(), dim=-1)
    see = lambda sh, d: 0.5 + torch.einsum("nvk,nkc->nvc", harmonics(d), sh[:, :48].reshape(-1, 16, 3))                          # noqa: E731
    for seed in range(40):
        pos, new, (other,) = varied(xyz, fea, [view], np.random.default_rng(seed))
        flip = (pos / xyz)[0].round()
        assert torch.allclose(pos, xyz * flip) and flip.abs().eq(1).all()
        there = shape(new)
        assert torch.allclose(there, flip[:, None] * shape(fea) * flip, atol=1e-9) and torch.equal(new[:, 48:52], fea[:, 48:52])
        before, after = see(fea, way), see(new, way * flip)             # (seen from the mirrored side: a colour of the scene, lighter or darker by one number)
        ratio = after[..., :, None] / before[..., None, :]
        same = ratio.flatten(0, 1).std(0) < 1e-6 * ratio.flatten(0, 1).mean(0).abs()
        assert same.sum(0).eq(1).all() and same.sum(1).eq(1).all() and ratio.flatten(0, 1).mean(0)[same].sub(1).abs().max() < 0.9
        a, b = (fr.matrices(v, "cpu") for v in (view, other))           # the mirrored camera sees the mirrored points where they were
        points = torch.cat([xyz.float(), torch.ones(200, 1)], 1)
        assert torch.allclose(points @ a[0], torch.cat([pos.float(), torch.ones(200, 1)], 1) @ b[0], atol=1e-4)
        assert torch.allclose(points @ a[1], torch.cat([pos.float(), torch.ones(200, 1)], 1) @ b[1], atol=1e-4) and torch.allclose(a[2] * flip.float(), b[2], atol=1e-4)
        flips.add(tuple(flip.tolist()))
        orders.add(tuple(same.long().argmax(1).tolist()))
    assert len(flips) == 8 and len(orders) >= 4


def test_fcgs_restorer_learns_from_rows_drawn_by_what_they_count():
    import torch

    from gsclab import fcgs_restorer as R

    scenes, nets = [], {}
    for k in (5, 6):
        s, net = _restorer_scene(300, k)
        gen = torch.Generator().manual_seed(k)
        counts = torch.rand(300, 4, generator=gen).pow(6) * (torch.rand(300, 1, generator=gen) > 0.2)
        s.own[:40] -= 1.5                                                   # (dark ones: some of what is wrong there lies below 0)
        s.weigh(counts * 7, torch.randn(4, 3, generator=gen) * 3)
        assert abs(s.counts.sum(1).mean() - 1) < 1e-5
        scenes.append(s)
    torch.manual_seed(0)
    with torch.no_grad():
        net.last[-1].weight.normal_(0, 0.02)

    def whole(s, more):                                                     # the errors written out, view by view
        way = torch.nn.functional.normalize(s.pos[:, None] - s.eyes, dim=-1)
        sh = R.harmonics(way)
        colour = lambda c: (torch.einsum("nvk,nkc->nvc", sh, c.view(-1, 16, 3)) + 0.5).clamp_min(0)                                # noqa: E731
        own, dec = s.own.float(), s.dec.float()
        e = ((colour(dec + more) - colour(own)).pow(2).sum(2) * s.counts).sum(1) + 0.01 * (dec + more - own).pow(2).sum(1) * s.counts.sum(1)
        return e.sum() / s.counts.sum(1).sqrt().sum()

    every = torch.arange(300)
    had = [whole(s, torch.zeros(300, 48)) for s in scenes]
    assert all(abs(s.size / h - 1) < 0.05 for s, h in zip(scenes, had, strict=True))
    left = sum(whole(s, s.corrected(net, every)[:, :48]) / s.size for s in scenes) / 2
    taught = [q for n, q in net.named_parameters() if not n.startswith("form.")]                                                    # (the geometry is not learnt from rows)
    slope = torch.cat([g.flatten() for g in torch.autograd.grad(left, taught)])
    few = scenes[0].excerpt(60)                                             # (only what 60 draws read: the same numbers for them)
    whole_scene = [torch.nonzero((scenes[0].pos == p).all(1))[0, 0] for p in few.pos[: len(few.own)]]
    assert len(few.own) == len(few.turn.unique()) < 60 == len(few.turn) and len(few.own) < len(few.pos) <= 300 and (scenes[0].counts[torch.stack(whole_scene)].sum(1) > 0).all()
    assert torch.allclose(few.corrected(net, torch.arange(len(few.own))), scenes[0].corrected(net, torch.stack(whole_scene)), atol=1e-5)
    assert all(torch.equal(a, b) for a, b in zip(few.views(torch.arange(len(few.own))), scenes[0].views(torch.stack(whole_scene)), strict=True))
    scenes = [s.excerpt(200000) for s in scenes]                            # (so many draws that they stand for the scene)
    net.zero_grad(set_to_none=True)
    got = [R.row_step({"near": net}, scenes, 2048) for _ in range(40)]      # (their slopes add up)
    mine = torch.cat([q.grad.flatten() / 40 for q in taught])
    assert net.form.weight.grad is None or not net.form.weight.grad.any()
    assert abs(torch.stack([g["near"] for g in got]).mean() / left - 1) < 0.03 and abs(torch.stack([g["decoded"] for g in got]).mean() - 1) < 0.05
    assert torch.nn.functional.cosine_similarity(slope, mine, dim=0) > 0.98 and abs(mine.norm() / slope.norm() - 1) < 0.1
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        last = R.row_step({"near": net}, scenes, 512)
        opt.step()
    assert last["near"] < 0.4 * last["decoded"]


def test_fcgs_restorer_rows_with_each_scene_s_own_change_in_place():
    """Scenes whose colours err by a law of their own, linear in the decoded numbers: a network that has learnt nothing is as good as the law once every scene's change stands beside it, on rows that the
    change has not seen; and what `changes` finds is the solution of the least squares."""
    import torch

    from gsclab import fcgs_restorer as R

    scenes = []
    for k in (5, 6, 7):
        s, net = _restorer_scene(4000, k, kind="own+")
        gen = torch.Generator().manual_seed(k)
        x = (torch.cat([s.dec.float(), s.geo], 1) - net.mean[1]) / net.std[1]
        law = x @ torch.randn(56, 48, generator=gen) * 0.02
        s.own = torch.where(s.fea[:, None], s.dec.float() + law, s.dec.float() + 0.004 * torch.tanh(law)).half()
        net.error[:, 0] = law.pow(2).mean(0).sqrt() * 2
        s.weigh(torch.rand(4000, 4, generator=gen).pow(4), torch.randn(4, 3, generator=gen) * 3)
        scenes.append(s.excerpt(20000))
    torch.manual_seed(0)
    plain = R.row_step({"own": net}, scenes, 6000)
    assert plain["own"] == plain["decoded"] and not net.last[0].weight.grad.any()                                # (its last layer is 0: what it reads learns nothing by itself,
    own = R.row_step({"own": net}, scenes, 6000, fitted=True)
    assert own["own"] < 0.1 * own["decoded"] and net.last[0].weight.grad.any()                                   # but it does from the scenes' own changes)
    s, f = scenes[0], scenes[0].fits["own"]
    assert set(s.fits) == {"own"} and scenes[1].fits["own"] is not f
    i = s.drawn(20000)
    with torch.no_grad(), R.Asked(net) as read:
        by = net(*s.shown(net, i))
    x, w = torch.nn.functional.pad(read[0], (0, 1), value=1.0).double(), s.counts[i].sum(1).sqrt().double()
    f.xx.zero_(), f.xy.zero_()
    f.add(read[0], (s.own[i] - s.dec[i]).float() - by[:, :48], s.fea[i], w.float(), 1.0)
    d = R.changes([f])[0].double()
    for p, here in enumerate((s.fea[i], ~s.fea[i])):
        a, b, v = x[here], (s.own[i] - s.dec[i])[here].double(), w[here][:, None]
        best = lambda c: ((a @ c - b).pow(2) * v).sum() / (b.pow(2) * v).sum()                                    # noqa: E731
        true = torch.linalg.lstsq(a * v.sqrt(), b * v.sqrt(), driver="gelsd").solution
        assert best(true) <= best(d[p, :, :48]) < best(true) + 0.02 and not d[p, :, 48:].any()
    f.add(read[0], torch.zeros(20000, 48), s.fea[i], w.float(), 0.0)                                              # (nothing left of the older rows)
    assert not R.changes([f]).any()


@pytest.mark.parametrize("kind", ["own", "near+"])
def test_fcgs_restorer_s_own_last_layer_follows_what_the_scenes_ask_for(kind):
    """The network's own last layer moves towards the scenes' changes, what stands beside it moves back: what both make together, and what the rows would ask for, stays."""
    import torch

    from gsclab import fcgs_restorer as R

    scenes = []
    for k, rate in ((5, 0), (6, 1), (7, 1)):
        s, made = _restorer_scene(1200, k, kind=kind)
        net = made if k == 5 else net                                                                            # (one network; the scenes at both of its rates)
        gen = torch.Generator().manual_seed(k)
        s.rate = rate
        s.weigh(torch.rand(1200, 4, generator=gen).pow(4), torch.randn(4, 3, generator=gen) * 3)
        scenes.append(s)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in (net.last[-1], net.form):
            m.weight.normal_(0, 0.02, generator=gen)
            m.bias.normal_(0, 0.02, generator=gen)
    F, every = net.form.in_features + 1, torch.arange(1200)
    ask = torch.randn(3, 2, F, 56, generator=gen) * 0.02                                                         # (in units of the coding's error)
    for s, a in zip(scenes, ask):
        s.change = {kind.rstrip("+"): a * net.sizes(s.rate)[:, None], "another": a}
        s.fits = {"it": R.Fitted(s, net)}
    before = [s.corrected(net, every) for s in scenes], R.changes([s.fits["it"] for s in scenes]), [s.corrected(net, every[:0]) for s in scenes]
    bare = [net(*s.shown(net, every)) for s in scenes]
    for name in (kind.rstrip("+"), "it"):
        asked = ask.mean(0) * 0.5
        R.follow(net, name, scenes, asked)
        if name != "it":                                                                                         # (the pictures' phase: the changes that were solved)
            assert all(torch.allclose(s.corrected(net, every), b, atol=2e-5) for s, b in zip(scenes, before[0], strict=True))
            assert all(torch.equal(s.change["another"], a) for s, a in zip(scenes, ask))
            now = [net(*s.shown(net, every)) for s in scenes]
            true = [s.corrected(net, every) for s in scenes]
            assert sum((a - b).norm() for a, b in zip(now, true)) < 0.9 * sum((a - b).norm() for a, b in zip(bare, true))                         # (by itself it comes closer to what they ask for)
        else:                                                                                                    # (the rows' phase: the least squares ask for so much less; what holds them back is small)
            moved = torch.stack([asked[..., :48] * net.sizes(s.rate)[:, None, :48] for s in scenes])
            left = R.changes([s.fits["it"] for s in scenes])[..., :48]
            x = [R.nn.functional.pad(h, (0, 1), value=1.0) for h in [_read_by(net, s, every) for s in scenes]]
            for h, a, b, c, s in zip(x, before[1][..., :48], left, moved, scenes):
                for p, here in enumerate((s.fea, ~s.fea)):
                    assert ((h[here] @ (a[p] - c[p] - b[p])).norm() < 0.05 * (h[here] @ c[p]).norm())


def _read_by(net, s, i):
    """What the network's last layer reads of the scene's rows i."""
    import torch

    from gsclab.fcgs_restorer import Asked

    with torch.no_grad(), Asked(net) as read:
        net(*s.shown(net, i))
    return read[0]


def test_table_coder_gives_back_what_it_wrote_and_costs_little_more_than_the_law():
    import numpy as np

    from gsclab import table_coder as T

    rng, group, kind = np.random.default_rng(0), np.arange(48) // 3, np.repeat([0, 1, 2, 3], [3, 9, 15, 21])
    size = np.geomspace(4, 0.05, 65)[:, None]
    falling = np.round(rng.laplace(size=(3, 2, 65, 48)) * size).astype(np.int64)
    for q in (falling, np.zeros((2, 65, 48), np.int32), rng.integers(-100000, 100000, (3, 5, 48)), rng.integers(-3, 4, 48).astype(np.int16)):
        assert np.array_equal(T.read(T.write(q, group, kind), q.shape, group, kind), q)
    assert np.array_equal(T.read(T.write(np.array([[-7]])), (1, 1)), [[-7]]) and T.write(np.zeros((0, 3), int)) == b"" and T.read(b"", (0, 3)).shape == (0, 3)
    below = lambda x: np.where(x < 0, 0.5 * np.exp(-np.abs(x)), 1 - 0.5 * np.exp(-np.abs(x)))                                         # noqa: E731
    law = -np.log2(below((falling + 0.5) / size) - below((falling - 0.5) / size)).sum() / 8                                             # (bytes, had the reader known every size)
    assert law < len(T.write(falling, group, kind)) < 1.1 * law
    assert len(T.write(np.zeros((9, 2, 257, 48), int), group, kind)) < 40


def test_cuda_on_cpu_runs_a_kernel_s_threads_together():
    """gsclab.cuda_on_cpu: shared memory, the block's and the warps' meetings, votes, atomics; and threads that wait for ever are told."""
    import torch

    from gsclab.cuda_on_cpu import compiled

    source = """
extern "C" __global__ void __launch_bounds__(64) sums(const float* __restrict__ a, float* __restrict__ out, unsigned* bits, const int n, const float times)
{
    __shared__ float kept[64];
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    float v = i < n ? a[i] : 0.0f;
    kept[threadIdx.x] = v;
    __syncthreads();
    const float other = kept[63 - threadIdx.x];
    for (int far = 16; far; far >>= 1) v += __shfl_xor_sync(0xffffffffu, v, far);
    if (!lane) atomicAdd(out, v * times);
    bits[2 * blockIdx.x + threadIdx.x / 32] = __ballot_sync(0xffffffffu, other > 0.5f);
    const int all = __syncthreads_and(other >= 0.0f);
    if (!threadIdx.x && all) atomicAdd(out + 1, 1.0f);
}
"""
    a = torch.rand(1000, generator=torch.Generator().manual_seed(0))
    out, bits, b = torch.zeros(2), torch.zeros(32, dtype=torch.int32), torch.cat([a, torch.zeros(24)])
    compiled(source, "sums")(grid=(16, 1, 1), block=(64, 1, 1), args=[a, out, bits, 1000, 2.0])
    assert abs(float(out[0]) - 2 * float(a.sum())) < 1e-2 and float(out[1]) == 16
    assert [int(v) & 0xffffffff for v in bits] == [sum(int(b[64 * k + 63 - 32 * w - lane] > 0.5) << lane for lane in range(32)) for k in range(16) for w in range(2)]
    with pytest.raises(RuntimeError, match="wait for each other"):
        compiled('extern "C" __global__ void stuck(int* a) { if (threadIdx.x) __syncthreads(); }', "stuck")(block=(4, 1, 1), args=[bits])


def _plain_picture(pos, geo, colours, view):
    """(picture [3, H, W], the Gaussians in the order of their depth, what each weighs in the picture) as 3DGS's rasteriser makes it, in double precision with every pixel asked about every Gaussian; torch's
    autograd goes back through it. (As there, the limit of 0.99 for a pixel's alpha lets the slope pass.)"""
    import torch

    from gsclab import fcgs_render as fr
    from gsclab.fcgs_restorer import harmonics

    d, W, H = torch.float64, view.width, view.height
    pos, geo, colours = pos.to(d), geo.to(d), colours.to(d)
    m, full, eye = (v.to(d) for v in fr.matrices(view, "cpu"))
    tx, ty = math.tan(view.fovx / 2), math.tan(view.fovy / 2)
    t, h = pos @ m[:3, :3] + m[3, :3], torch.cat([pos, torch.ones(len(pos), 1, dtype=d)], 1) @ full
    order = t[:, 2].argsort(stable=True)
    order = order[t[order, 2] > 0.2]
    pos, geo, colours, t, h = (v[order] for v in (pos, geo, colours, t, h))
    place = ((h[:, :2] / (h[:, 3:] + 1e-7) + 1) * torch.tensor([W, H], dtype=d) - 1) * 0.5
    w, x, y, z = torch.nn.functional.normalize(geo[:, 4:8]).unbind(1)
    turn = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x),
                        1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
    cov = turn @ torch.diag_embed(torch.exp(2 * geo[:, 1:4])) @ turn.transpose(1, 2)
    over, down = (t[:, 0] / t[:, 2]).clamp(-1.3 * tx, 1.3 * tx), (t[:, 1] / t[:, 2]).clamp(-1.3 * ty, 1.3 * ty)
    axes = m[:3, :3].T                                                  # the camera's, in the world
    t0, t1 = W / (2 * tx) / t[:, 2:3] * (axes[0] - over[:, None] * axes[2]), H / (2 * ty) / t[:, 2:3] * (axes[1] - down[:, None] * axes[2])
    a, b, c = (torch.einsum("ni,nij,nj->n", p, cov, q) + more for p, q, more in ((t0, t0, 0.3), (t0, t1, 0), (t1, t1, 0.3)))
    det, mid = a * c - b * b, (a + c) / 2
    radius = torch.ceil(3 * (mid + (mid * mid - det).clamp_min(0.1).sqrt()).sqrt()).detach()[:, None]
    py, px = (v.flatten().to(d) for v in torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij"))
    inside = torch.ones(len(pos), H * W, dtype=torch.bool)
    for p, k in ((px, 0), (py, 1)):                                     # the tiles of the square of three standard deviations
        at = place[:, k: k + 1].detach()
        inside &= (p // 16 >= torch.trunc((at - radius) / 16)) & (p // 16 < torch.trunc((at + radius + 15) / 16))
    dx, dy = place[:, :1] - px, place[:, 1:] - py
    raw = torch.sigmoid(geo[:, :1]) * torch.exp(-0.5 * ((c / det)[:, None] * dx * dx + (a / det)[:, None] * dy * dy) + (b / det)[:, None] * dx * dy)
    alpha = (raw + (raw.clamp_max(0.99) - raw).detach()) * (inside & (raw >= 1 / 255)).detach()
    after = torch.cumprod(1 - alpha, 0)
    light = alpha * torch.cat([torch.ones(1, H * W, dtype=d), after[:-1]]) * (after >= 1e-4).detach()
    rgb = (torch.einsum("nk,nkc->nc", harmonics(torch.nn.functional.normalize(pos - eye, dim=1)), colours.view(-1, 16, 3)) + 0.5).clamp_min(0)
    return (rgb.T @ light).view(3, H, W), order, light.detach().sum(1)


def _seen_scene(n, seed, width=61, height=45, device="cpu"):
    """Gaussians of all sizes and shapes around a place that a view looks at, some of them behind it."""
    import numpy as np
    import torch

    from gsclab.fcgs_render import View

    gen = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=gen) * 2.4 - 1.2
    geo = torch.cat([torch.randn(n, 1, generator=gen) * 2.5, torch.randn(n, 3, generator=gen) * 1.1 - 3.4, torch.randn(n, 4, generator=gen)], 1)
    colours = torch.cat([torch.randn(n, 3, generator=gen) * 1.2, torch.randn(n, 45, generator=gen) * 0.2], 1)
    turn = np.linalg.qr(torch.randn(3, 3, generator=gen).double().numpy())[0]
    view = View("made up", None, turn * np.sign(np.linalg.det(turn)), np.array([0.1, -0.05, 1.1]), 1.0, 0.75, width, height)
    return (*(v.to(device) for v in (pos, geo, colours, torch.rand(3, height, width, generator=gen))), view)


def _towards(eye, target):
    """(R, T) of a gsclab.fcgs_render.View that stands at `eye` and looks at `target`."""
    import numpy as np

    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    turn = np.stack([x, np.cross(z, x), z])                             # world to camera
    return turn.T, -turn @ np.asarray(eye, float)


def _slopes_agree(mine, true, limits=(2e-5, 2e-5, 2e-5, 2e-5)):
    for limit, cols in zip(limits, (slice(0, 48), slice(48, 49), slice(49, 52), slice(52, 56))):
        off = float((mine[:, cols] - true[:, cols]).norm() / true[:, cols].norm())
        assert off < limit, (cols, off)


def _plain_way(pos, geo, colours, want, view):
    """(the picture, [n, 56] the slopes of its squared error by colours and geo, [n] what each Gaussian weighs in it) in double precision, on the processor."""
    import torch

    g, c = geo.double().requires_grad_(True), colours.double().requires_grad_(True)
    true, order, weights = _plain_picture(pos, g, c, view)
    by = torch.cat(torch.autograd.grad((true.clamp(0, 1) - want.double()).pow(2).mean(), (c, g)), 1)
    return true.detach(), by, torch.zeros(len(pos), dtype=torch.float64).index_add_(0, order, weights)


def test_fcgs_way_back_is_autograd_s_way_on_the_processor():
    """The own kernels, run on the processor, give the picture and the slopes of its squared error that autograd finds through the plain one; and later pictures, which use the first one's room, are alike."""
    import torch

    from gsclab import fcgs_way_back as WB

    for n, seed in ((250, 0), (700, 1)):
        pos, geo, colours, want, view = _seen_scene(n, seed)
        eye = WB.Eye(view, "cpu")
        out, light, picture, crowded = WB.way(eye, pos, geo, colours, want, 2 / want.numel(), shown=True)
        true, by, weights = _plain_way(pos, geo, colours, want, view)
        assert not crowded and float((picture - true).abs().max()) < 1e-4 and float(true.mean()) > 0.1
        assert torch.allclose(light.double(), weights, atol=1e-4, rtol=1e-4) and int((light > 0).sum()) < 0.8 * n and not out[light == 0].any()
        _slopes_agree(out.double(), by)
        again, _, none, crowded = WB.way(eye, pos, geo, colours, want, 2 / want.numel())
        assert none is None and not crowded and torch.equal(again, out)
        # There and back by two kernels: the same picture and sums, and the sums are linear in what is sent back.
        tiles = WB.room(n, "cpu")
        WB.kernel("forms_of", False)(grid=(-(-n // 256), 1, 1), block=(256, 1, 1), args=[pos.contiguous(), geo.contiguous(), colours.contiguous(), eye.m, eye.full, eye.eye, *tiles, n, eye.W, eye.H, *eye.lens])
        sums, whole, _ = WB.by_tiles(eye, tiles, want, 2 / want.numel(), shown=True)
        alone, went, crowded = WB.there(eye, tiles)
        assert torch.equal(alone, whole) and not crowded and float(went[1].min()) < 0.5 and int(went[2].max()) > 10
        by = 2 / want.numel() * (alone - want) * (alone <= 1)
        assert torch.allclose(WB.back(eye, tiles, went, by), sums, rtol=1e-6, atol=1e-7 * float(sums.abs().max()))
        two = WB.back(eye, tiles, went, 3 * by.flip(0).contiguous()) - 3 * WB.back(eye, tiles, went, by.flip(0).contiguous())
        assert float(two[:, :7].abs().max()) < 1e-5 * float(sums.abs().max())
    eye.room = 100
    assert WB.way(eye, pos, geo, colours, want, 2 / want.numel())[3]


@pytest.mark.parametrize("kind, many", [("near", 1), ("near+", 4), ("means", 2)])
def test_fcgs_layer_step_is_the_layer_s_and_the_picture_s_slopes(kind, many, monkeypatch):
    """The fused step gives what the corrections, the picture's slopes and the layer's give one after another, also when the features are laid out in several parts, and names the rows that hold light."""
    import torch

    from gsclab import fcgs_layer_step as ST, fcgs_sent_layer as SL, fcgs_way_back as WB
    from gsclab.fcgs_render import View

    monkeypatch.setattr(ST, "BLOCK", 64)
    s, net = _restorer_scene(900, 5, kind=kind)
    layer = SL.Layer(s, net, many)
    gen = torch.Generator().manual_seed(1)
    z, want = torch.randn(layer.none().shape, generator=gen) * 0.03, torch.rand(3, 45, 61, generator=gen)
    eye = WB.Eye(View("made up", None, *_towards([1.4, 1.2, -1.0], [0.5, 0.5, 0.5]), 0.6, 0.45, 61, 45), "cpu")
    for share, at_once in ((1.0, 1 << 19), (0.6, 128), (0.0, 64)):
        monkeypatch.setattr(ST, "AT_ONCE", at_once)
        ST.kernel.cache_clear()
        seen = layer._named((torch.rand(900, generator=gen) < share).nonzero()[:, 0].int())
        g, lit, crowded = ST.slope(layer, z, eye, want, seen, 3.0)
        if not share:
            assert not g.any() and not len(lit) and not crowded
            continue
        rows, now = layer.numbers(seen), layer.corrections(z, seen)
        by, light, _, _ = WB.way(eye, s.pos[rows], s.geo[rows] + now[:, 48:], s.dec[rows].float() + now[:, :48], want, 3.0)
        true = layer.slope(by, now, seen)
        assert not crowded and torch.equal(lit, light > 0) and 50 < int(lit.sum()) < len(rows)
        assert float((g - true).norm() / true.norm()) < 1e-3 and g.shape == z.shape
        for a, b in zip(g.flatten(0, 1), true.flatten(0, 1)):
            assert float((a - b).norm()) <= 1e-3 * float(b.norm()) + 1e-6 * float(true.norm())
        # With something between the picture and what is sent back, and with noise in the error's place at the same picture.
        noise = torch.randint(0, 2, want.shape, generator=gen).float() - 0.5
        same, again, crowded, by_noise = ST.slope(layer, z, eye, want, seen, 3.0, lambda off: off * 1.0, noise)
        assert not crowded and torch.equal(again, lit) and float((same - g).norm() / g.norm()) < 1e-5
        apart = g - ST.slope(layer, z, eye, want + noise, seen, 3.0)[0]
        assert float((by_noise - apart).norm() / apart.norm()) < 1e-4
        less = ST.slope(layer, z, eye, want, seen, 3.0, lambda off: off - off.mean((1, 2), keepdim=True))
        assert len(less) == 3 and 1e-3 < float((less[0] - g).norm() / g.norm())


def test_fcgs_way_back_is_the_rasteriser_s_way():
    """On the card: the picture and the slopes that double precision gives; and on a larger one the installed rasteriser's, for the Gaussians of which that one gives the same slopes twice (of long thin ones right in
    front of the camera it does not: in the entries of the inverse covariance their last digits cancel)."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    from gsclab import fcgs_restorer as R, fcgs_way_back as WB

    few = _seen_scene(700, 1)
    out, light, picture, crowded = WB.way(WB.Eye(few[4]), *(v.cuda() for v in few[:4]), 2 / few[3].numel(), shown=True)
    true, by, weights = _plain_way(*few)
    assert not crowded and float((picture.cpu() - true).abs().max()) < 1e-4 and torch.allclose(light.cpu().double(), weights, atol=1e-4, rtol=1e-4)
    _slopes_agree(out.cpu().double(), by)

    pos, geo, colours, want, view = _seen_scene(20000, 2, 415, 330, "cuda")
    geo[:, 1:4] -= 1.2
    out, light, picture, crowded = WB.way(WB.Eye(view), pos, geo, colours, want, 2 / want.numel(), shown=True)

    def installed():
        g, c = geo.clone().requires_grad_(True), colours.clone().requires_grad_(True)
        shown = R.draw(pos, g, view, c)
        return shown.detach(), torch.cat(torch.autograd.grad((shown.clamp(0, 1) - want).pow(2).mean(), (c, g)), 1)

    (true, by), (_, again) = installed(), installed()
    assert not crowded and float((picture - true).abs().max()) < 1e-2 and float((picture - true).abs().mean()) < 1e-5
    assert not by[light == 0].any() and 100 < int((light > 0).sum()) < len(pos)
    same = torch.stack([(again[:, k] - by[:, k]).norm(dim=1) <= 0.01 * by[:, k].norm(dim=1) for k in (slice(49, 52), slice(52, 56))]).all(0)
    assert same.float().mean() > 0.99
    _slopes_agree(out[same], by[same], (1e-4, 1e-4, 1e-3, 1e-3))


def test_fcgs_sent_layer_paces_along_the_slopes_axes():
    """gsclab.fcgs_sent_layer.Axes: turns there and back, new ones at the steps 32, 64 ... until `until`; where the numbers and the features are tied to each other steps paced number by number come farther
    along them."""
    import torch

    from gsclab.fcgs_sent_layer import Axes

    gen = torch.Generator().manual_seed(3)
    F, boxes = 12, 3

    def tied(n, spread):
        q = torch.linalg.qr(torch.randn(n, n, generator=gen))[0]
        return q * torch.logspace(0, -spread, n) @ q.T
    by_feature, by_number, goal = tied(F, 2), torch.stack([tied(56, 2) for _ in range(boxes * 2)]).view(boxes, 2, 56, 56), torch.randn(boxes, 2, F, 56, generator=gen)
    slope = lambda z: by_feature @ (z - goal) @ by_number                                                                                # noqa: E731

    axes = Axes(goal, 100)
    x, turned = torch.randn_like(goal), []
    for k in range(1, 300):
        g, before = slope(goal + torch.randn(goal.shape, generator=gen)), axes.right
        assert torch.allclose(axes.back(axes.take(g)), g, atol=1e-4)
        if not torch.equal(before, axes.right):
            turned.append(k)
    assert turned == [32, 64] and torch.allclose(axes.back(axes.there(x)), x, atol=1e-5) and torch.allclose(axes.there(x).norm(), x.norm())
    c = axes.there(slope(goal + torch.randn(400, *goal.shape, generator=gen)))                                                           # (slopes that it has not seen: along the axes they go together less)
    together = lambda a: (a - torch.diag_embed(a.diagonal(dim1=-2, dim2=-1))).pow(2).sum() / a.pow(2).sum()                             # noqa: E731
    plain = slope(goal + torch.randn(400, *goal.shape, generator=gen))
    assert together((c.transpose(3, 4) @ c).sum(0)) < 0.1 * together((plain.transpose(3, 4) @ plain).sum(0))

    def walked(with_axes):
        z, v, axes = torch.zeros_like(goal), torch.zeros_like(goal), Axes(goal, 200 if with_axes else 0)
        noise = torch.Generator().manual_seed(9)
        for k in range(400):
            g = axes.take(slope(z + torch.randn(goal.shape, generator=noise)))
            v.lerp_(g * g, 0.05)
            z = z - 0.02 * (1 - k / 400) * axes.back(g / ((v / (1 - 0.95 ** (k + 1))).sqrt() + 1e-12))
        return ((z - goal) * slope(z)).sum().item()
    plain, better, start = walked(False), walked(True), (goal * -slope(torch.zeros_like(goal))).sum().item()
    assert better < 0.8 * plain < 0.1 * start, (start, plain, better)


def test_fcgs_sent_layer_s_steps_begin_without_the_even_errors(monkeypatch):
    """What goes back of a picture's error is without the means of its squares at first, and all of it at the end; it is a symmetric way that never turns an error around, also where squares end at the border. And the
    pictures that are kept for the steps come back to 11, 11 and 10 bits."""
    import torch

    from gsclab import fcgs_sent_layer as SL

    gen = torch.Generator().manual_seed(0)
    off = torch.randn(3, 101, 130, generator=gen, dtype=torch.double) + 0.5
    assert torch.allclose(SL.uneven(off, 1.0), off)
    first = SL.uneven(off, 0.0)
    for rows, columns in ((slice(0, 48), slice(48, 96)), (slice(96, 101), slice(96, 130))):
        a, b = off[:, rows, columns], first[:, rows, columns]
        assert torch.allclose(b.mean((1, 2)), SL.HELD * a.mean((1, 2))) and torch.allclose(b - b.mean((1, 2), keepdim=True), a - a.mean((1, 2), keepdim=True))
    half = SL.uneven(off, 0.5)[:, :48, :48].mean() / off[:, :48, :48].mean()
    assert abs(float(half) / SL.HELD ** 0.5 - 1) < 1e-9
    other = torch.randn(3, 101, 130, generator=gen, dtype=torch.double)
    assert abs(float((other * SL.uneven(off, 0.3)).sum() / (SL.uneven(other, 0.3) * off).sum()) - 1) < 1e-9 and float((other * SL.uneven(other, 0.0)).sum()) > 0
    want = torch.rand(3, 101, 130, generator=gen)
    want[:, 0, :2] = torch.tensor([0.0, 1.0])
    kept = SL.packed(want)
    again = SL.unpacked(kept)
    assert kept.dtype == torch.int32 and kept.shape == (101, 130) and torch.equal(again[:, 0, :2], want[:, 0, :2])
    assert all(float((a - b).abs().max()) <= 0.5001 / most for a, b, most in zip(again, want, (2047, 2047, 1023)))


def test_fcgs_sent_layer_walks_again_with_more_room(monkeypatch):
    import numpy as np
    import torch

    from gsclab import fcgs_layer_step, fcgs_way_back
    from gsclab import fcgs_render as fr
    from gsclab import fcgs_sent_layer as L

    spares, real, eye = [], fcgs_layer_step.slope, fcgs_way_back.Eye
    monkeypatch.setattr(fcgs_way_back, "Eye", lambda view, device, spare: spares.append(spare) or eye(view, device, spare))
    s, net = _restorer_scene(300, 4, "cpu", "near")
    views = [fr.View(str(k), None, np.eye(3), np.array([-0.5, -0.5 + 0.1 * k, 1.5]), 0.9, 0.7, 64, 48) for k in range(3)]
    monkeypatch.setattr(L.Layer, "_shown", lambda layer, view: (torch.full((3, 48, 64), 0.4), layer._named(torch.arange(len(layer.rows), dtype=torch.int32))))
    layer = L.Layer(s, net)
    plain = layer.solve(views, 4, 0.01, 1.0)
    ties, many = layer.ties.clone(), len(spares)
    assert set(spares) == {1.5}

    def crowded(*args, **named):
        g, lit, more, *rest = real(*args, **named)
        return g, lit, torch.ones_like(more) if spares[-1] < 4 else more, *rest
    monkeypatch.setattr(fcgs_layer_step, "slope", crowded)
    again = layer.solve(views, 4, 0.01, 1.0)
    assert torch.equal(again, plain) and torch.equal(layer.ties, ties) and spares[many:] == [1.5] * many + [4.0] * many
    monkeypatch.setattr(fcgs_layer_step, "slope", lambda *a, **b: (lambda r: (*r[:2], torch.ones_like(r[2]), *r[3:]))(real(*a, **b)))
    with pytest.raises(RuntimeError, match="16 times"):
        layer.solve(views, 4, 0.01, 1.0)


def test_fcgs_sent_layer_cameras_along_the_way():
    import numpy as np

    from gsclab import fcgs_render as fr
    from gsclab import fcgs_sent_layer as L

    turn = lambda a: np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])               # noqa: E731
    angles = np.r_[np.linspace(0, 1, 50), np.linspace(3, 4, 50)]                                                  # (a circle walked in two parts, with a leap between them)
    views = [fr.View(str(k), None, turn(a).T, np.array([0, 0, 2.5]), 0.9, 0.7, 160, 120) for k, a in enumerate(angles)]
    eye, angle = lambda v: -v.R @ v.T, lambda v: np.arctan2(v.R[0, 2], v.R[2, 2])                                 # noqa: E731
    way = L.along_the_way(views, 1000)
    assert len(way) == 1000 and np.bincount([int(v.name) for v in way], minlength=100).tolist() == [10] * 100
    sign, places = np.sign(angle(views[10])), {}
    for v in way:
        j, a = int(v.name), sign * angle(v) % (2 * np.pi)
        assert np.allclose(v.R @ v.R.T, np.eye(3), atol=1e-6) and (v.width, v.fovx) == (160, 0.9)
        last = j in (49, 99)
        assert angles[j] - 1e-6 <= a <= (angles[j] if last else angles[j + 1]) + 1e-6
        assert abs(np.linalg.norm(eye(v)) - 2.5) < 1e-2                                                           # (a chord of a small arc)
        if not last:
            places.setdefault(j, []).append((a - angles[j]) / (angles[j + 1] - angles[j]))
    every = np.concatenate(list(places.values()))
    assert abs(every.mean() - 0.5) < 0.03 and abs(np.mean(every < 0.25) - 0.25) < 0.05
    assert L.along_the_way(views, 1000)[3].T.tolist() == way[3].T.tolist() != L.along_the_way(views, 1000, 1)[3].T.tolist() and L.along_the_way(views[:1], 3)[2] is views[0]


@pytest.mark.parametrize("kind", ["own", "near", "near+", "pooled+", "means"])
def test_fcgs_sent_layer_is_what_the_network_makes_of_the_change(kind):
    import torch

    from gsclab import fcgs_sent_layer as L

    s, net = _restorer_scene(2500, 6, kind=kind)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        net.last[-1].weight.normal_(0, 0.02, generator=gen)
        net.form.weight.normal_(0, 0.02, generator=gen)
    layer = L.Layer(s, net)
    same = lambda z: torch.allclose(layer.corrections(z), s.all(net).float(), atol=3e-3)                         # noqa: E731
    s.change = {net.kind: layer.matrices(layer.none())}
    assert same(layer.none())                                                                                    # (nothing sent: the shared network's own, but for the bend)
    paths = lambda n: (lambda rows, ends, x, first: x.split([ends[0], len(x) - ends[0]]))(*L.features(s, n))       # noqa: E731
    kept = layer.x.split([layer.fea, len(s.pos) - layer.fea])
    assert layer.fea == int(s.fea.sum()) and s.fea[layer.rows[: layer.fea]].all() and torch.equal(layer.rows.sort().values, torch.arange(2500))
    for p, h in enumerate(paths(net)):                                                                           # (axes in which the features are of one size and do not go together)
        y = h.double() @ layer.turn[p].double()
        assert kept[p].dtype == torch.int8 and (kept[p].double() / L.FINE - y.clamp(-127 / L.FINE, 127 / L.FINE)).abs().max() < 0.51 / L.FINE + 2e-2 * y.abs().max()
        g, size = y.T @ y / len(y), torch.linalg.eigvalsh(h.double().T @ h.double() / len(h)).flip(0)
        far = size > 2 * L.LEAST * size[0]
        assert torch.allclose(g[far][:, far], torch.eye(int(far.sum()), dtype=torch.float64), atol=2e-2)
    z = torch.randn(layer.none().shape, generator=gen) * 0.02
    s.change = {net.kind: layer.matrices(z)}
    moved, off = ((layer.corrections(z) - v) / net.sizes(1)[(~s.fea).long()] for v in (layer.corrections(layer.none()), s.all(net).float()))
    assert moved.pow(2).mean() > 1e-3 and off.pow(2).mean() < 2e-3 * moved.pow(2).mean()                         # (the features are kept in 8 bits: a thousandth of what they do is lost)
    s.change = {net.kind: layer.matrices(z * 100)}
    far, unit = s.all(net).float().abs(), net.sizes(1)
    assert (far[s.fea] <= L.MOST * unit[0] * 1.001 + 1e-4).all() and (far[~s.fea, :48] <= 0.5 * net.step[1] + 1e-4).all() and (far[~s.fea, 48:] <= L.MOST * unit[1, 48:] * 1.001).all()
    levels = L.levels_of(layer.asked, 0.005)
    codes = L.written(L.rounded(z, levels), levels)                                                              # (what is sent, and what it gives back)
    assert (L.read(codes, z.shape[2], "cpu") - z).abs().max() <= 0.00276 and len(codes) < z.numel()
    net.axes[1] = layer.turn.roll(1, 2) * 2                                                                      # (axes that the network brings with it: these are taken, as they are)
    of = L.Layer(s, net)
    off = (of.corrections(z.roll(1, 2) / 2) - layer.corrections(z)) / net.sizes(1)[(~s.fea).long()]
    assert torch.equal(of.turn, net.axes[1]) and off.pow(2).mean() < 4e-3 * moved.pow(2).mean()
    s.change = {}
    plain = s.all(net).float()
    s.change = {"another": layer.matrices(z)}
    assert (s.all(net).float() - plain).abs().max() < 2e-3                                                       # (another network's change is not this one's)
    by, d = torch.randn(2500, 56, generator=gen), torch.randn(z.shape, generator=gen) * 1e-4                     # (the slope at nothing: no row of the feq path stands at its end)
    f = lambda t: float((layer.corrections(t).double() * by).sum())                                             # noqa: E731
    assert float((layer.slope(by.clone(), layer.corrections(layer.none())) * d).sum()) == pytest.approx((f(d) - f(-d)) / 2, rel=2e-2, abs=1e-3)
    seen = layer._named((torch.rand(2500, generator=gen) < 0.3).nonzero()[:, 0].int())                           # (the same for some of the rows alone)
    rows, every, only = layer.numbers(seen), layer.corrections(z), torch.zeros_like(by)
    only[rows] = by[rows]
    assert torch.allclose(layer.corrections(z, seen), every[rows], atol=1e-5) and torch.allclose(layer.slope(by[rows], every[rows], seen), layer.slope(only, every), rtol=1e-3, atol=1e-3)


def test_fcgs_restorer_measures_the_axes_by_rate_and_path_over_scenes(monkeypatch):
    """Every rate of every scene is decoded from the scene's own numbers, and the axes are those of the mean of the scenes' mean products."""
    import torch

    from gsclab import fcgs_restorer as R
    from gsclab import fcgs_sent_layer as L

    made = {(i, r): _restorer_scene(1500 + 300 * i, 10 + i + 5 * r, kind="near+")[0] for i in range(2) for r in range(2)}
    nets = {k: _restorer_scene(500, 6, kind=k)[1] for k in ("near+", "own")}
    monkeypatch.setattr(R.fb, "read_gaussians_cpu", lambda ply: (torch.full((3, 3), float(ply)), torch.full((3, 56), 10 + float(ply))))
    asked = []

    def decoded(model, run, r, xyz, fea, sets):
        assert xyz.shape == (3, 3) and fea.shape == (3, 56) and fea[0, 0] == xyz[0, 0] + 10 and model == ("first", "second")[r] and sets == 2
        asked.append((int(xyz[0, 0]), r))
        s = made[asked[-1]]
        s.rate = r
        return s

    monkeypatch.setattr(R, "Decoded", decoded)
    R.measured_axes(nets, ["first", "second"], None, [0, 1], rows=1 << 13)
    assert asked == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for net in nets.values():
        for r in range(2):
            whole = torch.zeros(2, *net.axes.shape[2:], dtype=torch.float64)
            for i in range(2):
                _, (cut, n), x, _ = L.features(made[i, r], net)
                whole += torch.stack([L.moment(x[: cut]), L.moment(x[cut: n])]) / 2
            for p in range(2):
                own = net.axes[r, p].double()
                g, size = own.T @ whole[p] @ own, torch.linalg.eigvalsh(whole[p]).flip(0)
                far = size > 2 * L.LEAST * size[0]
                assert torch.allclose(g[far][:, far], torch.eye(int(far.sum()), dtype=torch.float64), atol=2e-2), (r, p)


@pytest.mark.parametrize("kind", ["near+", "means"])
def test_fcgs_sent_layer_with_boxes_adds_each_box_s_matrix(kind):
    import torch

    from gsclab import fcgs_sent_layer as L

    s, net = _restorer_scene(2500, 7, kind=kind)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        net.last[-1].weight.normal_(0, 0.02, generator=gen)
        net.form.weight.normal_(0, 0.02, generator=gen)
    box = L.boxes(s.pos, 4)
    size, order = torch.bincount(box), torch.randperm(2500, generator=gen)
    assert len(size) == 4 and size.max() - size.min() <= 2 and torch.equal(L.boxes(s.pos[order], 4), box[order]) and not L.boxes(s.pos, 1).any()
    flat = torch.stack([s.pos[box == g].amax(0) - s.pos[box == g].amin(0) for g in range(4)])
    assert flat.prod(1).sum() < 1.01                                                                             # (the boxes do not lie in each other)
    assert torch.bincount(L.boxes(torch.zeros(5, 3), 8), minlength=8).sum() == 5                                 # (rows that all lie in one place)
    _, (fea, _), x, _ = L.features(s, net)
    net.axes[1] = torch.stack([L.axes_of(L.moment(h)) for h in (x[:fea], x[fea:])])
    one, layer = L.Layer(s, net), L.Layer(s, net, 4)
    z = torch.randn(layer.none().shape, generator=gen) * 0.02
    assert z.shape == (5, 2, *one.none().shape[2:]) and torch.equal(layer.rows.sort().values, torch.arange(2500))
    parts = torch.tensor_split(layer.rows, layer.ends[:-1])
    assert [len(v) for v in parts] == [int(((box == g) & (s.fea == p)).sum()) for p in (True, False) for g in range(4)] and all((s.fea[v] == (k < 4)).all() and (box[v] == k % 4).all() for k, v in enumerate(parts))
    got = layer.corrections(z)
    for g in range(4):                                                                                           # (a box's rows: the scene's matrix and its own; what the network makes is kept in fp16)
        assert torch.allclose(got[box == g], one.corrections(z[:1] + z[g + 1])[box == g], atol=1e-4)
    sent = lambda z, levels: L.written(L.rounded(z, levels), levels)                                             # noqa: E731
    alike = L.levels_of(torch.ones(5, 2, 56), 0.005)
    codes = sent(z, alike)
    back = L.read(codes, z.shape[2], "cpu")
    assert back.shape == z.shape and (back - z).abs().max() <= 0.00276 and len(sent(z[:1], alike[:1])) < 0.3 * len(codes)            # (a level is a quarter of an octave: steps up to a twelfth off)
    asked = torch.logspace(-1.5, 1.5, 56).expand(5, 2, 56).clone()
    asked[0] *= 256
    levels = L.levels_of(asked, 0.02)                                                                            # (what is asked for more comes in finer steps, the scene's matrix, too)
    steps, back = L.steps_at(levels), L.read(sent(z, levels), z.shape[2], "cpu")
    assert ((back - z).abs() <= steps / 2 + 1e-6).all() and (steps[0] * 8 == steps[1]).all() and (steps[1:, :, :, 1:] <= steps[1:, :, :, :-1]).all() and 11 < steps[1, 0, 0, 0] / steps[1, 0, 0, -1] < 16
    assert steps[1:].log().mean().exp() == pytest.approx(0.02, rel=0.05) and len(sent(z, levels)) < 0.7 * len(codes)
    assert torch.equal(L.levels_of(asked * 7, 0.02), levels) and L.levels_of(torch.zeros(1, 2, 56), 0.02).unique().numel() == 1
    assert [L.many_for(n, 500, 200) for n in (1, 199999, 200000, 806314, 4922066, 10 ** 8)] == [1, 1, 2, 8, 32, 256] and [L.many_for(n, 250, 200) for n in (10 ** 6, 10 ** 8)] == [16, 512]
    by, d = torch.randn(2500, 56, generator=gen), torch.randn(z.shape, generator=gen) * 1e-4
    f = lambda t: float((layer.corrections(t).double() * by).sum())                                             # noqa: E731
    slope = layer.slope(by.clone(), layer.corrections(layer.none()))
    assert float((slope * d).sum()) == pytest.approx((f(d) - f(-d)) / 2, rel=2e-2, abs=1e-3) and torch.allclose(slope[0], slope[1:].sum(0), rtol=1e-3, atol=1e-5)
    seen = layer._named((torch.rand(2500, generator=gen) < 0.3).nonzero()[:, 0].int())
    rows, only = layer.numbers(seen), torch.zeros_like(by)
    only[rows] = by[rows]
    assert torch.allclose(layer.corrections(z, seen), got[rows], atol=1e-5) and torch.allclose(layer.slope(by[rows], got[rows], seen), layer.slope(only, got), rtol=1e-3, atol=1e-3)
    for some in layer._drawn()[:2]:                                                                              # (the second voice's rows: from everywhere, by box and path)
        rows = layer.numbers(some)
        assert len(rows) == min(L.DRAWN, 4 * 2500) and len(rows.unique()) > 0.9 * 2500 and torch.allclose(layer.corrections(z, some), got[rows], atol=1e-5)


def test_fcgs_sent_layer_rounded_where_no_picture_looks():
    """gsclab.fcgs_sent_layer.rounded: with the pictures' ties between the features the same steps leave far less of an error that is seen, in nearly as few bytes, and what the scene's own matrix loses the
    boxes make good."""
    import torch

    from gsclab import fcgs_sent_layer as L

    gen, F = torch.Generator().manual_seed(5), 80
    x = torch.randn(4, 2, 30, F, generator=gen) * torch.logspace(0, -1, F)
    ties, z = x.transpose(2, 3) @ x / 30, torch.randn(5, 2, F, 56, generator=gen) * 0.05
    levels = L.levels_of(torch.ones(5, 2, 56), 0.04)
    steps = L.steps_at(levels)

    def seen(q):                                                        # of each box's whole matrix, the scene's with its own
        off = (q * steps - z)[1:] + (q * steps - z)[:1]
        return (off.transpose(2, 3) @ ties @ off).diagonal(dim1=2, dim2=3).mean().item()
    order, asks = L.followers(ties)
    assert order.shape == (8, F) and asks.shape == (8, F, F) and torch.equal(asks.tril(-1), torch.zeros(8, F, F)) and torch.allclose(asks.diagonal(dim1=1, dim2=2), torch.ones(8, F))
    plain, led = L.rounded(z, levels), L.rounded(z, levels, (order, asks))
    assert torch.equal(led, led.round()) and led.shape == z.shape and torch.equal(led[0], plain[0]) and seen(led) < 0.1 * seen(plain)
    assert len(L.written(led, levels)) < 1.05 * len(L.written(plain, levels)) and torch.equal(L.read(L.written(led, levels), F, "cpu"), led * steps)
    alone = torch.eye(F).expand(4, 2, F, F)                                                                      # (features that no picture ties to each other: each number to the nearest)
    assert torch.equal(L.rounded(z[:1], levels[:1], L.followers(alone[:1])), plain[:1])
    whole = z[1:] + z[:1] - plain[:1] * steps[:1]
    assert torch.equal(L.rounded(z, levels, L.followers(alone))[1:], (whole / steps[1:]).round())


def test_fcgs_sent_layer_s_steps_are_those_that_pay_best(monkeypatch):
    """Layer.sent on made-up pictures (the summed corrections, seen through a matrix a view): the steps whose bytes and error weigh least together; a large file takes finer ones than a small one."""
    import torch

    from gsclab import fcgs_restorer as R
    from gsclab import fcgs_sent_layer as L

    s, net = _restorer_scene(2500, 11, kind="near")
    layer, gen = L.Layer(s, net, 4), torch.Generator().manual_seed(2)
    z = torch.randn(layer.none().shape, generator=gen) * 0.05
    true = layer.corrections(z)
    true = true + 0.33 * true[torch.randperm(2500, generator=gen)]                                               # (what Z makes of the decoded rows is most of the truth, not all)
    s.own, s.own_geo = (s.dec.float() + true[:, :48]).half(), s.geo + true[:, 48:]
    monkeypatch.setattr(R, "draw", lambda pos, geo, view, colours: 0.5 + view @ torch.cat([colours, geo], 1))
    views = [torch.randn(300, 2500, generator=gen) * 1e-3 for _ in range(3)]
    layer.asked = torch.ones(5, 2, 56)
    at = 0.005, 0.02, 0.08, 0.3
    codes, tried = layer.sent(z, views, 1e6, at)
    assert [t[0] for t in tried] == list(at) and all(a[1] < b[1] and a[2] > b[2] for a, b in zip(tried, tried[1:])) and tried[0][1] < 0.2
    cost = [(1e6 + b) * e ** L.POWER for _, e, b in tried]
    levels = L.levels_of(layer.asked, at[cost.index(min(cost))])
    assert codes == L.written(L.rounded(z, levels), levels)
    assert len(layer.sent(z, views, 1e7, at)[0]) > len(layer.sent(z, views, 1e4, at)[0])


def test_fcgs_restorer_s_training_goes_on_from_where_it_was_left(tmp_path, monkeypatch):
    """After a save and a coming back: the same scenes next, the same draws, the same steps to the bit where the scenes on the card do not matter."""
    import copy

    import numpy as np
    import torch

    import gsclab.fcgs_restorer as FR

    plys = [Path(f"/x/scene{k}/point_cloud/iteration_30000/point_cloud.ply") for k in range(5)]
    monkeypatch.setattr(FR.Coming, "read", staticmethod(lambda ply: FR.scene_id(ply)))

    def begin():
        torch.manual_seed(3)
        nets = {"a": torch.nn.Linear(4, 2), "b": torch.nn.Linear(4, 2)}
        means = {k: copy.deepcopy(n) for k, n in nets.items()}
        opts = {k: torch.optim.AdamW(n.parameters(), lr=1e-2) for k, n in nets.items()}
        plans = [torch.optim.lr_scheduler.OneCycleLR(o, 1e-2, total_steps=20) for o in opts.values()]
        rng, gen = np.random.default_rng(7), torch.Generator().manual_seed(7)
        return nets, means, opts, plans, rng, gen, FR.Coming(plys, rng, 23)

    def steps(state, many):
        nets, means, opts, plans, rng, gen, coming = state
        names, draws = [], []
        for _ in range(many):
            names.append(coming.take())
            draws.append(int(rng.integers(1000)))
            x = torch.randn(8, 4, generator=gen)
            for k, net in nets.items():
                opts[k].zero_grad()
                net(x).pow(2).sum().backward()
                opts[k].step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(means[k].parameters()), list(net.parameters()), 0.5)
            for plan in plans:
                plan.step()
        return names, draws

    first = begin()
    steps(first, 7)
    FR.leave(tmp_path / "state.pt", 7, *first, [2, 0], 12.5)
    names, draws = steps(first, 6)
    again = begin()
    assert FR.come_back(tmp_path / "state.pt", *again) == (7, [2, 0], 12.5)
    assert steps(again, 6) == (names, draws)
    for part in (0, 1):
        for k in ("a", "b"):
            assert all(torch.equal(x, y) for x, y in zip(first[part][k].parameters(), again[part][k].parameters()))
    assert [p.get_last_lr() for p in first[3]] == [p.get_last_lr() for p in again[3]]
    for state in (first, again):
        state[-1].close()
    other = begin()
    other[-1].order.reverse()
    with pytest.raises(AssertionError):
        FR.come_back(tmp_path / "state.pt", *other)


def test_fcgs_restorer_with_a_skip_begins_as_the_network_without_one():
    import torch

    from gsclab import fcgs_restorer as R
    from gsclab import fcgs_sent_layer as L

    s, net = _restorer_scene(1500, 2)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        net.last[-1].weight.normal_(0, 0.02, generator=gen)
        net.form.weight.normal_(0, 0.02, generator=gen)
    wide = R.with_skip(net, {k: getattr(net, k) for k in R.UNITS})
    assert wide.form.in_features == 64 + 280 and torch.allclose(s.all(wide).float(), s.all(net).float(), atol=2e-3)
    a, b, c = (L.features(s, n)[2] for n in (net, R.Numbers({k: getattr(net, k) for k in R.UNITS}, "means"), wide))
    assert torch.allclose(c[:, :-1].float(), torch.cat([a[:, :64], b[:, :-1]], 1).float(), atol=2e-3)
    state = {"nets": {"near": wide.state_dict()}, "width": 64, "rates": [1, 2]}
    assert R.made(state, "near", "cpu").skip and torch.equal(R.made(state, "near", "cpu").form.weight, wide.form.weight)


def test_fcgs_sent_layer_solved_on_pictures_lowers_their_error():
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    from gsclab import fcgs_render as fr
    from gsclab import fcgs_restorer as R
    from gsclab import fcgs_sent_layer as L

    s, net = _restorer_scene(3000, 4, "cuda")
    turn = lambda a: np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])               # noqa: E731
    views = [fr.View(str(k), None, turn(a).T, turn(a) @ np.array([-0.5, -0.5, -0.5]) + np.array([0, 0, 2.5]), 0.9, 0.7, 160, 120) for k, a in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False))]
    base, layer = R.decoder_error(s, views[::2]), L.Layer(s, net)
    inside = fr.View("in", None, np.eye(3), np.array([-0.5, -0.5, -0.2]), 0.9, 0.7, 160, 120)
    want, seen = layer._shown(inside)                                                                            # (the rows that a view does not show are not missed in it)
    rows = layer.numbers(seen)
    assert 0 < len(rows) < len(s.pos) and torch.equal(want, R.draw(s.pos, s.own_geo, inside, s.own.float()).clamp(0, 1))
    assert torch.allclose(R.draw(s.pos[rows], s.geo[rows], inside, s.dec[rows].float()), R.draw(s.pos, s.geo, inside, s.dec.float()), atol=1e-5)
    z, both = (layer.solve(views[::2], 200, 0.01, base, own=v) for v in (0.0, 3.0))
    true, unit = torch.cat([s.own.float() - s.dec.float(), s.own_geo - s.geo], 1), net.sizes(1)[(~s.fea).long()]
    far = [((layer.corrections(v) - true) / unit).clamp(-3, 3).pow(2).mean() for v in (layer.none(), z, both)]
    assert far[2] < 0.8 * min(far[:2])                                                                           # (the second voice: the rows' own errors)
    assert layer.asked.shape == (1, 2, 56) and layer.ties.shape == (1, 2, z.shape[2], z.shape[2])

    def pictures(v):
        d = layer.corrections(v)
        return torch.stack([R.draw(s.pos, s.geo + d[:, 48:], w, s.dec.float() + d[:, :48]) for w in views[::2]])
    ways, moved = torch.linalg.eigh(layer.ties[0].double())[1].float(), []                                       # (what the noise tells of the features: along the last of these axes the pictures move the most,
    for i in (-1, 0):                                                                                            #  along the first hardly at all)
        moved.append((pictures(both + 0.01 * ways[None, :, :, [i]]) - pictures(both)).pow(2).mean())
    assert moved[1] < 0.05 * moved[0]
    levels = L.levels_of(layer.asked, 0.1)
    q = L.read(L.written(L.rounded(both, levels, L.followers(layer.ties)), levels), z.shape[2])
    assert (pictures(q) - pictures(both)).pow(2).mean() < 0.1 * (pictures(layer.none()) - pictures(both)).pow(2).mean()
    d = layer.corrections(z)
    dec, geo = s.dec, s.geo
    s.dec = (dec.float() + d[:, :48]).half()
    colours = R.decoder_error(s, views[::2])                                                                     # (in the views that it was solved on: six of them say little of the others)
    s.geo = geo + d[:, 48:]
    assert R.decoder_error(s, views[::2]) < min(0.2 * base, 0.9 * colours)
    assert d[:, 49:52].mean() > 0.005                                                                            # (the rows were decoded too small)


def test_fcgs_restored_colours_reads_the_note_s_criteria(tmp_path):
    import numpy as np

    from gsclab import fcgs_restorer as R
    from gsclab.analysis import fcgs_restored_colours as A

    rng = np.random.default_rng(0)
    share = {"near": 0.4, "near_bare": 0.12, "means": 0.3, "own": 0.33, "dict": 0.39, "pooled": 0.4}

    def made(scale, n=40, gain=1.0, kinds=("near", "near_bare")):           # one scale a rate: how far the pictures err
        out = {}
        for k in range(n):
            top, lost = 29 + 3 * rng.standard_normal(), scale * (1 + 0.2 * rng.random())
            fcgs = {"psnr": top - lost, "error": 1e-4 * lost, "errors": [1e-4 * lost * v for v in (0.5, 1, 1.5)], "ssim": 0.9, "lpips": 0.15}
            arms, sent = {"fcgs": fcgs}, {}
            for kind in kinds:
                for seed in (0, 1):
                    e = gain * share[kind] * (1 + 0.02 * rng.standard_normal())
                    arms[A.arm(kind, seed)] = {"psnr": fcgs["psnr"] + e * lost, "error": fcgs["error"] * (1 - e), "ssim": 0.9 + 1e-3 * e, "lpips": 0.15 - 1e-3 * e,
                                               "errors": [v * (1 - e) * f for v, f in zip(fcgs["errors"], (4, 0.5, 0.5))]}                                    # (one view got worse: it counts as one view)
                    sent |= {A.arm(kind, seed): 8000} if kind != "near_bare" else {}
            out[f"s{k:02d}"] = {"arms": arms, "bytes": sent}
        return out

    records = {r: made(scale) for r, scale in zip(A.RATES, (0.08, 0.17, 0.48))}
    # (the means of the three rates must lie on one curve: the same scenes at every rate)
    for r in A.RATES[1:]:
        for sid, rec in records[r].items():
            shift = records[A.RATES[0]][sid]["arms"]["fcgs"]["psnr"] - rec["arms"]["fcgs"]["psnr"] - {"0.0004": 0.1, "0.0016": 0.4}[r]
            for a in rec["arms"].values():
                a["psnr"] += shift
    sizes = {r: {sid: b * 2 ** 20 * (1 + 0.3 * rng.random()) for sid in records[r]} for r, b in zip(A.RATES, (27.5, 21.2, 15.9))}
    one = records["0.0016"]["s03"]["arms"]
    assert abs(A.gains(records["0.0016"], "near")[0]["s03"] - (one["near_seed0"]["psnr"] - one["fcgs"]["psnr"])) < 1e-12 and A.gains(records["0.0016"], "near", "bytes")[1]["s03"] == 8
    assert abs(A.gains(records["0.0016"], "near", "error")[0]["s03"] - 100 * (1 - one["near_seed0"]["error"] / one["fcgs"]["error"])) < 0.1
    assert R.left(one["near_seed0"]["errors"], one["fcgs"]["errors"]) == pytest.approx(A.left(one["near_seed0"]["errors"], one["fcgs"]["errors"]))
    k, bare = A.curve(records, sizes, draws=300), A.curve(records, sizes, "near_bare", draws=300)
    assert k["rate_range"][0] < k["rate"] < k["rate_range"][1] < A.WORTH < bare["rate"] < 0 < bare["psnr"] < k["psnr_range"][0] < k["psnr"] < k["psnr_range"][1] and k["scenes"] == 40
    assert [round((m - b) * 2 ** 20) for b, _, m, _ in k["points"]] == [8000 + A.LENGTH] * 3 and all(m == b for b, _, m, _ in bare["points"])
    text = "\n".join(A.value(records, sizes))
    assert "**値打ちがある**" in text and "SSIMもLPIPSも、平均が2 SEを超えて悪くなるλはない" in text
    controls = {r: made(scale, 10, kinds=("means", "own", "dict", "pooled")) for r, scale in zip(A.JUDGED, (0.17, 0.48))}
    text = "\n".join(A.needed(records, controls, sizes))
    assert "**学習した読み方が要る**" in text and "**周りの行を読むことが要る**" in text and text.count("読み：") == 4 and "H103-A：`near` − `pooled`" in text and "**周りの行を注意で選んで読むことが要る**" not in text
    assert "揃ってから" in "\n".join(A.needed(records, controls))                                               # (without the files' sizes nothing is read)
    heavy = {r: {sid: rec | {"bytes": {a: 250000 if a.startswith("near") else 70000 for a in rec["bytes"]}} for sid, rec in v.items()} for r, v in records.items()}
    light = {r: {sid: rec | {"bytes": dict.fromkeys(rec["bytes"], 70000)} for sid, rec in v.items()} for r, v in controls.items()}
    one, size = heavy["0.0016"]["s03"], sizes["0.0016"]["s03"]                                               # (what an arm saves, its layer's bytes counted)
    assert A.saved(heavy["0.0016"], "near", sizes["0.0016"])[1]["s03"] == pytest.approx(100 * (1 - (1 + 250004 / size) * A.left(one["arms"]["near_seed1"]["errors"], one["arms"]["fcgs"]["errors"]) ** 0.26))
    text = "\n".join(A.needed(heavy, light, sizes))
    assert text.count("（層のバイトも数える）") == 4 and "`near` − `means` = ファイルの" in text
    dear = {r: {sid: rec | {"bytes": {a: 3000000 if a.startswith("near") else 70000 for a in rec["bytes"]}} for sid, rec in v.items()} for r, v in records.items()}
    assert "読み：**対照（手で決めた平均）のほうが良い**。（バイトを数えず、eだけなら" in "\n".join(A.needed(dear, light, sizes))
    share["dict"] = 0.45
    better = "\n".join(A.needed(records, {r: made(scale, 10, kinds=("means", "own", "dict")) for r, scale in zip(A.JUDGED, (0.17, 0.48))}, sizes))
    assert "**対照（学習した辞書を読む網）のほうが良い**" in better and better.count("読み：") == 3               # (a control that was not measured is not spoken of)
    up = {r: {sid: rec | {"arms": {a: v | {"psnr": v["psnr"] + (0.5 if a.startswith("near") else 0)} for a, v in rec["arms"].items()}} for sid, rec in v.items()} for r, v in records.items()}
    k = A.curve(up, sizes, draws=200)                                       # (corrected pictures that are better at the coarsest rate than the decoded ones at the finest)
    (small, _, more, _), (_, _, _, _), (large, _, least, _) = k["points"][0], k["points"][1], k["points"][2]
    assert k["rate"] is None and k["judged"] == "best" and k["best"] == pytest.approx(100 * (least / small - 1)) and k["best_range"][0] < k["best"] < k["best_range"][1] < A.WORTH and k["psnr"] > 0.4
    text = "\n".join(A.value(up, sizes))
    assert "BD-rate 定まらない" in text and "BD-rateが定まらないので、こちらで読む" in text and "**値打ちがある**" in text
    half = {r: made(scale, 10, 0.5) for r, scale in zip(A.RATES, (0.08, 0.17, 0.48))}
    assert "**一部だけ持ち越す**" in "\n".join(A.carried(records, half)) and "**持ち越す**" in "\n".join(A.carried(records, records))
    text = "\n".join(A.checks(records, {sid: {r: records[r][sid]["arms"]["fcgs"] for r in A.RATES} for sid in records["0.0001"]}, {"0.0016": {"s03": records["0.0016"]["s03"]}}))
    assert "最大 0.0e+00" in text and "（1本）：誤差の違いは最大 0.000%" in text and "すべて同じ" in text
    for rec in records["0.0001"].values():                                  # (one rate at which nothing is gained)
        for seed in (0, 1):
            rec["arms"][f"near_seed{seed}"]["psnr"] = rec["arms"]["fcgs"]["psnr"] + 0.001 * rng.standard_normal()
    assert "どのレートでも直る、とは言えない（1〜3を満たしたλ：4e-4、16e-4）" in "\n".join(A.value(records, sizes))
    folder = tmp_path / "quality" / "standard" / "lmb0.0004"
    folder.mkdir(parents=True)
    (folder / "results.json").write_text(json.dumps({"restorer": {"scenes": {"room": {"arms": {"fcgs": 1}}, "counter": {"arms": {"fcgs": 2}}}}}))
    assert A.load("standard", "0.0004", tmp_path) == {"room": {"arms": {"fcgs": 1}}} and A.load("official", "0.0004", tmp_path) is None
    assert "まだない" in A.block()                                           # (nothing is there: it says so)


def test_fcgs_restorer_varied_scene_renders_the_same_picture_in_other_colours():
    import numpy as np
    import pytest
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    from gsclab import fcgs_render as fr
    from gsclab import fcgs_restorer as R

    gen = torch.Generator().manual_seed(5)
    xyz, fea = torch.rand(3000, 3, generator=gen), torch.cat([torch.randn(3000, 48, generator=gen) * 0.1, torch.randn(3000, 1, generator=gen), torch.randn(3000, 3, generator=gen) * 0.3 - 3,
                                                              torch.randn(3000, 4, generator=gen)], 1)
    fea[:, :3] += 1                                                     # (no colour below 0: the rasteriser would cut it)
    view = fr.View("v", None, np.linalg.qr(np.eye(3) + 0.2 * np.random.default_rng(0).normal(size=(3, 3)))[0] * np.array([1, 1, 1.0]), np.array([-0.5, -0.5, 2.0]), 0.9, 0.7, 160, 120)
    picture = lambda p, f, v: R.draw(p.cuda(), f[:, 48:].cuda(), v, f[:, :48].cuda())                                            # noqa: E731
    one, weights = picture(xyz, fea, view), R.light(xyz.cuda(), fea[:, 48:].cuda(), view)
    assert one.max() > 0.2
    for seed in range(6):
        pos, new, (other,) = R.varied(xyz, fea, [view], np.random.default_rng(seed))
        assert torch.allclose(R.light(pos.cuda(), new[:, 48:].cuda(), other), weights, atol=2e-2 * float(weights.max()))
        two, lit = picture(pos, new, other), one.min(0).values > 0.05
        ratio = two[:, None, lit] / one[None, :, lit]
        same = ratio.std(2) < 5e-3 * ratio.mean(2)
        assert same.sum(0).eq(1).all() and same.sum(1).eq(1).all()


def test_fcgs_restorer_step_moves_along_the_picture_s_slope():
    import math

    import numpy as np
    import pytest
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    from gsclab import fcgs_render as fr
    from gsclab import fcgs_restorer as R

    s, net = _restorer_scene(3000, 4, "cuda")
    view = fr.View("v", None, np.eye(3), np.array([-0.5, -0.5, 2.0]), 0.9, 0.7, 160, 120)
    assert abs(fr.matrices(view)[2].cpu().numpy() - np.array([0.5, 0.5, -2.0])).max() < 1e-5
    torch.manual_seed(0)
    with torch.no_grad():
        net.last[-1].weight.normal_(0, 0.02)
        net.form.weight.normal_(0, 0.02)
    base, tile, every = R.decoder_error(s, [view]), (slice(20, 100), slice(40, 120)), torch.arange(3000, device="cuda")
    of = lambda colours, geo=s.geo: R.draw(s.pos, geo, view, colours)[:, tile[0], tile[1]].clamp(0, 1)                            # noqa: E731
    want = of(s.own.float(), s.own_geo)
    more = s.corrected(net, every)
    left, had = ((of(*c) - want).pow(2).mean() for c in ((s.dec.float() + more[:, :48], s.geo + more[:, 48:]), (s.dec.float(),)))
    whole = torch.autograd.grad(left / (base + R.FLOOR), list(net.parameters()))
    net.zero_grad(set_to_none=True)
    other = R.Restorer({k: getattr(net, k) for k in R.UNITS}, "dict", 64).cuda()
    seen = [R.picture_step({"near": net, "dict": other}, s, view, 4000, base, tile, share=1.0) for _ in range(40)]                      # (their slopes add up)
    close = lambda a, b, by: math.isclose(float(a), float(b), rel_tol=by)                                                            # noqa: E731
    assert all(close(g["near"], left, 2e-2) and close(g["dict"], had, 1e-4) and close(g["decoded"], had, 1e-4) for g in seen)
    a, b = torch.cat([g.flatten() for g in whole]), torch.cat([p.grad.flatten() / 40 for p in net.parameters()])
    assert torch.nn.functional.cosine_similarity(a, b, dim=0) > 0.98 and abs(b.norm() / a.norm() - 1) < 0.1
    seen = R.picture_step({"near": net}, s, view, 100, base)                                                                     # (the whole picture)
    assert close(seen["decoded"], base, 1e-3) and seen["rows"] < seen["lit"] <= 3000
    w, square = R.light(s.pos, s.geo, view), R.light(s.pos, s.geo, view, torch.Generator("cuda").manual_seed(0))
    assert (w >= 0).all() and ((square > 0) <= (w > 0)).all()


def test_spz_files_hold_what_the_format_gives_back(monkeypatch):
    """gsclab.spz_files: header, table and frames as the format's writer lays them out; read again, the numbers are those of which the restorer starts."""
    import struct

    import numpy as np
    import torch

    from gsclab import spz_files as F
    from gsclab.spz_restorer import SETTINGS, given_back

    monkeypatch.setattr(F, "AT_ONCE", 700)
    gen, n = torch.Generator().manual_seed(6), 3000
    xyz = torch.randn(n, 3, generator=gen) * 40
    fea = torch.cat([torch.randn(n, 3, generator=gen) * 1.5, torch.randn(n, 45, generator=gen) * 0.15, torch.randn(n, 1, generator=gen) * 6, torch.randn(n, 3, generator=gen) * 4 - 6,
                     torch.randn(n, 4, generator=gen) * 2], 1)
    sizes = []
    for setting in SETTINGS.values():
        data = F.written(xyz, fea, setting)
        pos, got = F.read(data)
        want = given_back(xyz, fea, setting)
        assert torch.equal(pos, want[0]) and torch.equal(got, want[1])
        table = [struct.unpack_from("<QQ", data, 32 + 16 * i) for i in range(6)]
        assert data[:4] == b"NGSP" and struct.unpack_from("<IIBBBBI", data, 4) == (4, n, 3, 12, 0, 6, 32) and not any(data[20:32])
        assert [full for _, full in table] == [n * w for w in (9, 1, 3, 3, 4, 45)] and len(data) == 32 + 6 * 16 + sum(size for size, _ in table)
        sizes.append(len(data))
    assert sizes[0] > sizes[1] > sizes[2]                               # (the settings stand from the finest to the coarsest)
    words = F.rotations(np.array([[1.0, -1e-5, 0.0, 0.5], [-1.0, 1e-5, 0.0, -0.5], [0.0, 0.0, 2.0, 0.0]]))
    assert words[0] >> 30 == 3 and words[0] >> 29 & 1 and not words[0] >> 19 & 1 and words[0] & 1023 == int(511 * 0.5 / 1.25 ** 0.5 / 0.5 ** 0.5 + 0.5)                # (a small negative number keeps its sign)
    assert words[1] >> 30 == 3 and words[1] & 1023 == words[0] & 1023 and words[2] == 1 << 30


def test_spz_restorer_s_curve_judges_every_setting_once(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import torch

    from gsclab import fcgs_rate_quality, fcgs_without_fm, main_memory
    from gsclab import fcgs_restorer as R
    from gsclab import spz_restorer as Z

    for name in ("Decoded", "fb", "step_of", "axes_of"):               # (put back after the test: `install` changes the restorer's module)
        monkeypatch.setattr(R, name, getattr(R, name))
    monkeypatch.setattr(Z.Base, "FCGS_ROOT", tmp_path / "settings")
    Z.install()
    plys = [tmp_path / f"{n}" / "a" / "b" / f"{k}.ply" for k, n in enumerate(("scene_b", "scene_a", "other"))]
    for k, p in enumerate(plys):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x" * (30 - 10 * k))
    done = []

    def judged(s, colours, views, whole, lpips):
        done.append((s.bits, tuple(colours), whole, lpips))
        return {name: {"psnr": 20.0 + sum(s.bits)} for name in colours}
    monkeypatch.setattr(fcgs_without_fm, "plys_of", lambda name: plys)
    monkeypatch.setattr(fcgs_rate_quality, "views_of", lambda ply: [1, 2, 3])
    monkeypatch.setattr(main_memory, "wait_for", lambda *a: None)
    monkeypatch.setattr(Z.fb, "read_gaussians_cpu", lambda ply: (torch.zeros(5, 3), torch.zeros(5, 56)))
    monkeypatch.setattr(Z, "Rounded", lambda bits, run, rate, xyz, fea, sets: SimpleNamespace(bits=bits, dec=xyz, own=xyz, own_geo=xyz))
    monkeypatch.setattr(R, "judged", judged)
    cfg = {"data.model_path": str(tmp_path / "out"), "rates": "7.6,5.4,3.2", "scene_set": "made", "scene": "scene_", "lpips": False}
    got = Z.curve(cfg)
    assert list(got["scenes"]) == ["scene_a", "scene_b"] and [d[0] for d in done] == [(7, 6), (5, 4), (3, 2)] * 2          # (the smaller one first)
    assert got["scenes"]["scene_b"]["arms"] == {"7.6": {"psnr": 33.0}, "uncompressed": {"psnr": 33.0}, "5.4": {"psnr": 29.0}, "3.2": {"psnr": 25.0}}
    assert done[0][1:] == (("7.6", "uncompressed"), ("7.6", "uncompressed"), False) and done[1][1] == ("5.4",) and got["scenes"]["scene_a"]["views"] == 3
    assert Z.curve(cfg) == got and len(done) == 6 and json.dumps(got)


def test_spz_restorer_s_scene_is_what_the_format_gives_back(tmp_path, monkeypatch):
    import numpy as np
    import torch

    from gsclab import fcgs_restorer as R
    from gsclab import spz_restorer as Z
    from gsclab.fcgs_rapid_near import program
    from gsclab.fcgs_sent_layer import Layer, axes_of, moment
    from gsclab.spz_base import restored, symbols

    for name in ("Decoded", "fb", "step_of", "axes_of"):               # (put back after the test: `install` changes the restorer's module)
        monkeypatch.setattr(R, name, getattr(R, name))
    monkeypatch.setattr(Z, "AT_ONCE", 700)
    monkeypatch.setattr(Z.Base, "FCGS_ROOT", tmp_path / "settings")
    Z.install()
    names = [R.fb.FCGS_ROOT / "checkpoints" / f"checkpoint_{setting}.pkl" for setting in Z.SETTINGS]                                      # (what a run that judges pictures takes for the codec's weights)
    assert len({f.read_bytes() for f in names}) == 5 and len(list(names[0].parent.iterdir())) == 5 and R.fb.STEP == 10 ** 6
    gen = torch.Generator().manual_seed(5)
    n = 2000
    xyz = torch.rand(n, 3, generator=gen) * 4 - 2
    fea = torch.cat([torch.randn(n, 3, generator=gen) * 0.5, torch.randn(n, 45, generator=gen) * 0.06, torch.randn(n, 1, generator=gen) * 4, torch.randn(n, 3, generator=gen) * 3 - 6,
                     torch.randn(n, 4, generator=gen) * 2], 1)
    for bits, (one, more) in Z.SETTINGS.items():                        # (what comes back lies in the step, and coded again it is itself)
        _, x = Z.given_back(xyz, fea, (one, more))
        off = (x - fea)[:, 3:48].abs()
        assert off[:, :9].max() <= 2.0 ** -one + 0.004 and off[:, 9:].max() <= 2.0 ** -more + 0.004 and torch.equal(Z.given_back(xyz, x, (one, more))[1][:, 3:48], x[:, 3:48]), bits
        assert len(x[:, 12:48].unique()) <= 2 ** more
    s = R.Decoded(R.fb.codec(5.4), program("cpu"), 0, xyz, fea, 2, "cpu")
    pos, got = restored(symbols(xyz.numpy(), fea.numpy()))
    assert torch.equal(s.pos, pos) and torch.equal(s.dec, got[:, :48].half()) and torch.equal(s.geo[:, 1:], got[:, 49:]) and s.fea.all()
    assert s.geo[:, 0].abs().max() <= Z.OPAQUE and torch.equal(s.geo[:, 0], got[:, 48].clamp(-Z.OPAQUE, Z.OPAQUE))
    assert (s.own - s.dec).abs()[:, 3:12].max() <= 0.0626 + 1e-3 and (s.own - s.dec).abs()[:, 12:].max() <= 0.126                          # (half a step, but for what lies beyond the format's range)
    assert (s.own_geo - s.geo)[:, 4:].abs().max() < 2e-3                                                                                  # (the rotations stand at one length and with one sign)
    assert (s.own_geo - s.geo)[:, 1:4].abs().max() <= 1 / 32 + 1e-4
    far = (s.pos[:, None] - s.pos[None]).pow(2).sum(2)
    far.fill_diagonal_(1e9)
    order = far.sort(1).values[:, : 63]
    asked = far.gather(1, s.near.long())
    assert s.near.shape == (n, 64) and torch.allclose(asked[:, :32], order[:, :32]) and torch.allclose(asked[:, 32:], order[:, 31:63])

    units = {"mean": torch.cat([s.dec.float(), s.geo], 1).mean(0)[None], "std": torch.cat([s.dec.float(), s.geo], 1).std(0)[None] + 1e-3, "step": torch.tensor([R.step_of((5, 4))]),
             "error": torch.stack([(s.own.float() - s.dec.float()).pow(2).mean(0).sqrt(), torch.zeros(48)])[None], "shape": torch.stack([(s.own_geo - s.geo).pow(2).mean(0).sqrt() + 1e-6, torch.zeros(8)])[None]}
    net = R.Restorer(units, "near", width=32, skip=True).eval()
    x = torch.randn(500, 32 + 280 + 1, generator=gen)
    net.axes.copy_(torch.stack([torch.stack([R.axes_of(moment(x)), R.axes_of(torch.zeros(313, 313, dtype=torch.float64))])]))
    assert net.axes.isfinite().all() and net.axes[0, 0].any() and not net.axes[0, 1].any() and not axes_of(torch.zeros(3, 3, dtype=torch.float64)).isfinite().all()
    layer = Layer(s, net, 2)                                            # (all rows go one way: the other way's rows are none)
    z = layer.none()
    assert not layer.corrections(z).any()
    z[0, 0, 3, 5], z[1, 0, 2, 9], z[:, 1] = 1.0, -1.0, 1.0
    by = layer.corrections(z)
    unit = units["error"][0, 0]
    assert by.isfinite().all() and by[:, 5].any() and by[:, 9].any() and (by[:, :48].abs() <= 1.5 * unit + 1e-6).all() and np.isfinite(by.numpy()).all()


def test_autopilot_starts_what_may_run_and_asks_for_claude_only_when_stuck(tmp_path, monkeypatch):
    """scripts/ops/autopilot.py: one start at a time and only where the steps before have ended well; a step that ends without its sign is started again, three times in all; only a standstill is urgent."""
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("autopilot", Path(__file__).resolve().parents[1] / "scripts/ops/autopilot.py")
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    living, through, started = set(), set(), []
    monkeypatch.setattr(A, "HOME", tmp_path)
    monkeypatch.setattr(A, "ROOT", tmp_path)
    monkeypatch.setattr(A, "alive", lambda name: name in living)
    monkeypatch.setattr(A, "finished", lambda step: step["name"] in through)
    monkeypatch.setattr(A, "launch", lambda step: (living.add(step["name"]), started.append(step["name"])))
    events = lambda: [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()] if (tmp_path / "events.jsonl").exists() else []  # noqa: E731
    step = lambda name, **more: {"name": name, "title": name, "run": name, "line": "x", **more}                                                     # noqa: E731
    config = {"queues_at_once": 1, "guests_at_once": 1, "step": [step("a", todo="write a"), step("b", needs=["a"]), step("c", kind="guest"), step("d")]}
    state, now = {}, 1e6
    assert A.turn(config, state, now, hold=True) == {"a": "ready", "b": "waiting", "c": "ready", "d": "ready"} and not started and not events()
    assert A.turn(config, state, now, hold=False)["a"] == "running" and started == ["a"]                       # (one at a time: the guest not yet)
    A.turn(config, state, now + A.GAP_S, hold=False)
    A.turn(config, state, now + 2 * A.GAP_S, hold=False)
    assert started == ["a", "c"]                                                                               # a queue's place is taken: neither b nor d
    living.clear(), through.add("a")                                                                           # a ended well, c without its sign
    seen = A.turn(config, state, now + 3 * A.GAP_S, hold=False)
    assert seen == {"a": "done", "b": "running", "c": "again", "d": "ready"} and [(e["step"], e["kind"], e["urgent"], e["text"]) for e in events()] == [("a", "done", False, "write a")]
    living.clear(), through.add("b")
    at = now + 3 * A.GAP_S
    for _ in range(3):                                                                                         # c is started twice more, d goes through
        at += A.AGAIN_S
        A.turn(config, state, at, hold=False)
        A.turn(config, state, at + A.GAP_S, hold=False)
        living.discard("c")
        if "d" in living:
            living.discard("d"), through.add("d")
    seen = A.turn(config, state, at + A.AGAIN_S, hold=False)
    assert seen == {"a": "done", "b": "done", "c": "failed", "d": "done"} and started.count("c") == A.TRIES and started.count("d") == 1
    assert [(e["step"], e["kind"]) for e in events() if e["urgent"]] == [("autopilot", "stuck")]               # said once, when nothing was left to start
    A.turn(config, state, at + 2 * A.AGAIN_S, hold=False)
    assert len([e for e in events() if e["urgent"]]) == 1 and "c：c | 失敗" in A.page(config, seen, False)
