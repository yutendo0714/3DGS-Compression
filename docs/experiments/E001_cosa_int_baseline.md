# E001：COSA-GS 整数版（QAT）ベースライン再現

- 開始：2026-11-02 / 状態：実行中（tmux `baselines`、`scripts/train/queue_E000_E001_baselines.sh`）
- W&B：group `E001`（job_type `codec`、tag `cosa-int`）
- 出力：`outputs/E001/<dataset>/<scene>/int_lmb<λ>/`

## 目的

1. 提案3案の比較基準となる公式COSA-GS（int版、15K+30K）を、本プロジェクトの環境で全13シーン×5レート再現する。
2. Pilot 0診断（E002）に使うcheckpointと実bitstreamを得る。

## 判定基準（事前に固定）

- COSA論文 Tables 11–13（float主設定）のデータセット平均に対し、PSNR ±0.1 dB、サイズ ±5% を「再現できた」の目安とする。外れた場合は原因（int/float差、乱数、環境）を調べて記録し、比較の基準には**本環境の実測値**を使う。
- 全runで`ledger.json`の成分合計＝`len(scene.bin)`（ランナーがassert）。

## 設定

- `python -m scaffold_codec_int.train config/codec30k_<dataset>.yaml data.source_path=... data.scaffold_model=outputs/scaffold15k/... train.lambda_rate=<λ>`
- λ：Mip-NeRF 360 = {0.0006, 0.001, 0.002, 0.004, 0.008}、Deep Blending / T&T = {0.001, 0.002, 0.004, 0.008, 0.016}。
- 実行順：Pilotシーン（playroom, drjohnson, bicycle, garden, room）の中間レート → 同シーンの残りレート → 他シーン。

## 結果

（runが完了するごとに追記。値は`results.json`、W&Bリンクは`docs/experiments/runs.jsonl`）

| dataset | scene | λ | PSNR | SSIM | LPIPS | MiB | 論文PSNR | 論文MiB | W&B |
|---|---|---|---|---|---|---|---|---|---|
