# E001：COSA-GS 整数版（QAT）ベースライン再現

- 開始：2026-11-02 / 状態：実行中（tmux `baselines`、`scripts/train/queue_E000_E001_baselines.sh`）
- W&B：group `E001`（job_type `codec`、tag `cosa-int`）
- 出力：`outputs/E001/<dataset>/<scene>/int_lmb<λ>/`

## 目的

1. 提案3案の比較基準となる公式COSA-GS（int版、15K+30K）を、本プロジェクトの環境で全13シーン×5レート再現する。
2. Pilot 0診断（E002）に使うcheckpointと実bitstreamを得る。

## 判定基準（事前に固定）

- COSA論文付録の**15+30K QAT**シーン別表（`configs/reference/cosa_paper_results.json`の`setting=qat_30k`、arXiv原典から抽出）のデータセット平均に対し、PSNR ±0.1 dB、サイズ ±5% を「再現できた」の目安とする。外れた場合は原因（int/float差、乱数、環境）を調べて記録し、比較の基準には**本環境の実測値**を使う。
- 全runで`ledger.json`の成分合計＝`len(scene.bin)`（ランナーがassert）。

## 設定

- `python -m scaffold_codec_int.train config/codec30k_<dataset>.yaml data.source_path=... data.scaffold_model=outputs/scaffold15k/... train.lambda_rate=<λ>`
- λ：Mip-NeRF 360 = {0.0006, 0.001, 0.002, 0.004, 0.008}、Deep Blending / T&T = {0.001, 0.002, 0.004, 0.008, 0.016}。
- 実行順：Pilotシーン（playroom, drjohnson, bicycle, garden, room）の中間レート → 同シーンの残りレート → 他シーン。

## 観察（runごとに追記）

- **playroom λ=0.004（2026-11-02）**：30.907 dB / 1.495 MiB。論文QAT値（30.967 dB / 1.440 MiB）に対し −0.06 dB / +3.8%で再現目安の範囲内。
  - **anchor latentが不使用になった**：`anchor_latent_coding_scale`が初期値4.0から3K iterまでに約0へ潰れ（量子化ステップが巨大）、30Kでも0.02。4本のlatent streamはどれも36 B（rANSのブロックヘッダ分のみ）で、全シンボルが0。文脈は実質的に座標由来の情報だけになっている。論文（float版、Mip-NeRF 360）はlatentを全体の3.4〜8.5%と報告しているので、int版（QAT）に固有の現象か、このシーン・レートでの性質かを、同条件のfloat版（tmux `float-pilot`）で切り分ける。
  - 25K時点の評価（mask確定直後）が31.034 dB / 1.5666 MB、30K（最終）が30.907 dB / 1.5678 MB。最後の5K iterでテストPSNRが0.13 dB下がった。公式プロトコル（30Kの最終値）に従って報告する。
  - 同時刻にfloat版playroomを並列実行したため、以降しばらくのrunの学習秒は単独実行より長い（計時は比較に使わない）。
- **playroom λ=0.004 float版（同じScaffold初期値）**：30.902 dB / 1.289 MiB（1,351,557 B）。latentは**回復**（スケール 0.005@500 iter → 0.54@5K → 1.15@30K、latent stream 137 kB＝全体の10.2%、特徴streamはint版の741 kB→390 kB）。論文float値（30.988 dB / 1.433 MiB）とは同じRD曲線上の別の点（−0.086 dB・−10%、論文曲線の傾き約0.0083 dB/%と整合）。
  - **int版は同PSNRでfloat版より16%大きい**。生の数値は再現目安（±0.1 dB、±5%）内だが、論文QAT曲線上で同PSNRに換算すると約12%大きい。int版ベースラインはlatent崩壊により弱い可能性が高い → [E003](E003_qat_latent_collapse.md)で原因を切り分ける。
- **drjohnson λ=0.004（2026-11-02）**：29.553 dB / 1.669 MiB（1,750,595 B、110,847 anchors）。論文QAT値（29.726 dB / 1.852 MiB）に対し −0.17 dB / −9.9%（同じ曲線上の低レート側の点に近い。1点のみなのでBDは未算出）。
  - latentは**部分的に生存**：latent coding scale 0.32（30K）、4チャネル中0・1が31.4 kB・41.4 kB（全体の4.2%）、2・3は全シンボル0。observer値域はlatent側と幾何文脈側が同程度（±25 vs 0〜32）で、playroomのような文脈の潰れは無い（[E003](E003_qat_latent_collapse.md)の追記参照）。
  - 2026-11-03追記：学習途中では崩壊していた（latent coding scale 5Kで2.2e-4、17Kで0.05以上へ回復）。「部分的に生存」は遅い回復の結果と考えられる。公式int設定のrunはこれまで全て2.5〜5K時点で崩壊状態にあり（E003の追記）、各runの状態は下表の「latent（全体比、崩壊）」列に記録する。
- **bicycle λ=0.002（2026-11-03）**：24.733 dB / 3.959 MiB（4,150,854 B、255,949 anchors。学習開始時は993,097）。論文QAT値（25.100 dB / 6.400 MiB）に対し −0.37 dB / −38.1%で、再現目安から大きく外れる。ただし論文曲線上の同サイズの点（λ=0.004と0.002の点の間の対数線形補間）と比べると、float曲線に対してPSNR −0.03 dB（SSIM −0.007、LPIPS +0.013）、QAT曲線に対して −0.10 dB（SSIM −0.015、LPIPS +0.022）。同じλでも論文より低レート側の点に落ちている。1点だけなので、判断は5点曲線（Phase B）で行う。
  - latentは一時崩壊（5Kでscale 1.8e-4、12Kで回復）、最終latent 3.95%（チャネル0・1のみ）。
  - 学習秒14,401はGPU共有下の値（計時は比較に使わない）。

## 結果

（runが完了するごとに追記。値は`results.json`、W&Bリンクは`docs/experiments/runs.jsonl`）

`python -m gsclab.analysis.baselines` で再生成（手で編集しない）。

<!-- results:start -->
### 各run（本環境 int版 vs 論文 15+30K QAT表）

latent崩壊：最終＝latent 4本が全体の0.5%未満（E003の定義）、一時＝5K時点のlatent coding scale < 0.01で、後に回復（scale ≥ 0.05になった最初の記録iter）。定義は[E003](E003_qat_latent_collapse.md)の追記。

| dataset | scene | λ | PSNR | SSIM | LPIPS | MiB | 論文PSNR | 論文MiB | ΔPSNR | Δサイズ | latent（全体比、崩壊） | 学習秒 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deep_blending | drjohnson | 0.004 | 29.553 | 0.9018 | 0.2729 | 1.669 | 29.726 | 1.852 | -0.172 | -9.9% | 4.16%、一時：17Kで回復 | 7519 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qou1p5lb) |
| deep_blending | playroom | 0.004 | 30.907 | 0.9084 | 0.2746 | 1.495 | 30.966 | 1.440 | -0.060 | +3.8% | 0.01%、最終 | 3191 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/02tcewdz) |
| mipnerf360 | bicycle | 0.002 | 24.733 | 0.6921 | 0.3494 | 3.959 | 25.100 | 6.400 | -0.367 | -38.1% | 3.95%、一時：12Kで回復 | 14401 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tnsvg1g4) |

### シーン別BD（論文QAT値を基準、PCHIP、2点以上の共通区間）

| dataset | scene | 点数 | BD-rate | BD-PSNR |
|---|---|---|---|---|

### データセット平均（全シーンが揃ったλのみ）

| dataset | λ | シーン数 | PSNR | MiB | 論文PSNR | 論文MiB |
|---|---|---|---|---|---|---|
| deep_blending | 0.004 | 2 | 30.230 | 1.582 | 30.346 | 1.646 |

### bitstream構成（ledger、全体に対する%）

| dataset | scene | λ | 座標 | latent | 特徴 | offset | mask | 位置スケール | Gauss.スケール | モデル+メタ | 特徴+offset |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deep_blending | drjohnson | 0.004 | 9.1 | 4.2 | 35.8 | 29.9 | 3.8 | 4.8 | 10.2 | 2.2 | 65.7 |
| deep_blending | playroom | 0.004 | 8.4 | 0.0 | 47.3 | 25.2 | 3.3 | 4.2 | 9.3 | 2.5 | 72.4 |
| mipnerf360 | bicycle | 0.002 | 10.7 | 4.0 | 47.2 | 20.0 | 2.6 | 4.7 | 10.0 | 0.9 | 67.2 |
<!-- results:end -->
