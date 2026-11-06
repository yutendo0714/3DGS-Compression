# E001：COSA-GS 整数版（QAT）ベースライン再現

- 開始：2026-11-02 / 状態：一時停止（2026-11-06 02:32、3案の実験にGPUを回すため。kitchen λ=0.001まで完了、再開は同じスクリプトで続きから）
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
| deep_blending | drjohnson | 0.001 | 29.936 | 0.9080 | 0.2557 | 3.543 | 29.979 | 3.756 | -0.044 | -5.7% | 3.29%、一時：17Kで回復 | 7572 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pe5i8nnf) |
| deep_blending | drjohnson | 0.002 | 29.835 | 0.9061 | 0.2610 | 2.531 | 29.907 | 2.670 | -0.072 | -5.2% | 3.76%、一時：19Kで回復 | 7704 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qgd834ng) |
| deep_blending | drjohnson | 0.004 | 29.553 | 0.9018 | 0.2729 | 1.669 | 29.726 | 1.852 | -0.172 | -9.9% | 4.16%、一時：17Kで回復 | 7519 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qou1p5lb) |
| deep_blending | drjohnson | 0.008 | 29.210 | 0.8949 | 0.2870 | 1.088 | 29.449 | 1.122 | -0.240 | -3.0% | 3.57%、一時：19.5Kで回復 | 7663 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pn2el418) |
| deep_blending | drjohnson | 0.016 | 28.695 | 0.8867 | 0.3027 | 0.727 | 28.701 | 0.768 | -0.005 | -5.4% | 7.61%、一時：15.5Kで回復 | 7424 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fkkf00sh) |
| deep_blending | playroom | 0.001 | 31.121 | 0.9134 | 0.2575 | 2.922 | 31.253 | 3.085 | -0.132 | -5.3% | 3.88%、一時：16.5Kで回復 | 4819 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/54eq1lrr) |
| deep_blending | playroom | 0.002 | 31.194 | 0.9121 | 0.2637 | 2.013 | 31.237 | 2.225 | -0.043 | -9.5% | 5.18%、一時：12Kで回復 | 7211 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tmw4ssyi) |
| deep_blending | playroom | 0.004 | 30.907 | 0.9084 | 0.2746 | 1.495 | 30.966 | 1.440 | -0.060 | +3.8% | 0.01%、最終 | 3191 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/02tcewdz) |
| deep_blending | playroom | 0.008 | 30.589 | 0.9032 | 0.2871 | 1.032 | 30.625 | 0.954 | -0.036 | +8.2% | 0.01%、最終 | 7274 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4u4uorj4) |
| deep_blending | playroom | 0.016 | 29.982 | 0.8946 | 0.3054 | 0.584 | 30.110 | 0.647 | -0.128 | -9.7% | 8.17%、一時：20Kで回復 | 7438 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9g2s79ys) |
| mipnerf360 | bicycle | 0.0006 | 25.044 | 0.7320 | 0.2906 | 10.605 | 25.251 | 11.951 | -0.206 | -11.3% | 2.07%、一時：14.5Kで回復 | 15335 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xcx54ify) |
| mipnerf360 | bicycle | 0.001 | 25.099 | 0.7267 | 0.3043 | 7.145 | 25.191 | 9.037 | -0.092 | -20.9% | 3.22%、一時：11.5Kで回復 | 7742 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/91v8if1h) |
| mipnerf360 | bicycle | 0.002 | 24.733 | 0.6921 | 0.3494 | 3.959 | 25.100 | 6.400 | -0.367 | -38.1% | 3.95%、一時：12Kで回復 | 14401 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tnsvg1g4) |
| mipnerf360 | bicycle | 0.004 | 24.368 | 0.6531 | 0.3890 | 2.169 | 24.670 | 2.925 | -0.302 | -25.9% | 5.94%、一時：12Kで回復 | 7192 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rzz0eala) |
| mipnerf360 | bicycle | 0.008 | 24.187 | 0.6576 | 0.3816 | 1.716 | 24.271 | 1.975 | -0.084 | -13.1% | 10.05%、一時：12.5Kで回復 | 7539 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lf0rsmps) |
| mipnerf360 | bonsai | 0.0006 | 32.957 | 0.9463 | 0.1879 | 4.837 | 33.160 | 5.451 | -0.204 | -11.3% | 3.08%、一時：13Kで回復 | 5001 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/takz3n4h) |
| mipnerf360 | bonsai | 0.001 | 32.830 | 0.9440 | 0.1928 | 3.808 | 33.020 | 4.250 | -0.190 | -10.4% | 3.05%、一時：15.5Kで回復 | 5127 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bmd4d7lw) |
| mipnerf360 | bonsai | 0.002 | 32.418 | 0.9383 | 0.2044 | 2.569 | 32.531 | 2.801 | -0.113 | -8.3% | 4.25%、一時：15.5Kで回復 | 4937 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bjqybowb) |
| mipnerf360 | bonsai | 0.004 | 31.802 | 0.9295 | 0.2210 | 1.730 | 31.983 | 1.878 | -0.180 | -7.9% | 5.29%、一時：11Kで回復 | 5137 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dusjdzzw) |
| mipnerf360 | bonsai | 0.008 | 30.672 | 0.9084 | 0.2570 | 0.980 | 30.908 | 1.104 | -0.235 | -11.2% | 6.42%、一時：14Kで回復 | 5089 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wrjd3lco) |
| mipnerf360 | counter | 0.0006 | 29.848 | 0.9156 | 0.1922 | 5.492 | 29.950 | 5.864 | -0.102 | -6.3% | 2.02%、一時：17.5Kで回復 | 3868 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/30rhhkrk) |
| mipnerf360 | counter | 0.001 | 29.748 | 0.9119 | 0.1998 | 4.436 | 29.828 | 4.808 | -0.080 | -7.7% | 1.80%、一時：16Kで回復 | 3913 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vp1382nj) |
| mipnerf360 | counter | 0.002 | 29.389 | 0.9006 | 0.2214 | 3.151 | 29.619 | 3.405 | -0.230 | -7.4% | 1.98%、一時：18Kで回復 | 3835 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cdemylid) |
| mipnerf360 | counter | 0.004 | 28.972 | 0.8861 | 0.2471 | 1.968 | 28.996 | 2.332 | -0.024 | -15.6% | 2.84%、一時：17.5Kで回復 | 3956 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fwc35qci) |
| mipnerf360 | counter | 0.008 | 28.074 | 0.8558 | 0.2936 | 1.105 | 28.493 | 1.289 | -0.419 | -14.3% | 3.50%、一時：14Kで回復 | 3935 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8v95jxqi) |
| mipnerf360 | flowers | 0.0006 | 21.402 | 0.5804 | 0.3793 | 9.972 | 21.398 | 10.074 | +0.004 | -1.0% | 1.72%、一時：16Kで回復 | 7333 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jc0k46bu) |
| mipnerf360 | flowers | 0.001 | 21.380 | 0.5769 | 0.3872 | 7.387 | 21.408 | 7.744 | -0.028 | -4.6% | 1.97%、一時：14.5Kで回復 | 7169 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ogd0pkah) |
| mipnerf360 | flowers | 0.002 | 21.362 | 0.5706 | 0.4006 | 4.764 | 21.389 | 5.217 | -0.027 | -8.7% | 1.91%、一時：12.5Kで回復 | 7370 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/06otxre6) |
| mipnerf360 | flowers | 0.004 | 21.215 | 0.5494 | 0.4289 | 2.793 | 21.259 | 3.051 | -0.044 | -8.5% | 2.93%、一時：11.5Kで回復 | 7249 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ncgar5v3) |
| mipnerf360 | flowers | 0.008 | 21.020 | 0.5322 | 0.4450 | 1.828 | 20.983 | 1.736 | +0.037 | +5.3% | 4.81%、一時：10Kで回復 | 7270 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hjpjjp9u) |
| mipnerf360 | garden | 0.0006 | 27.281 | 0.8409 | 0.1623 | 11.380 | 27.360 | 11.769 | -0.080 | -3.3% | 1.48%、一時：16Kで回復 | 7219 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3phu7gza) |
| mipnerf360 | garden | 0.001 | 27.017 | 0.8272 | 0.1889 | 8.122 | 27.128 | 8.620 | -0.111 | -5.8% | 1.96%、一時：12.5Kで回復 | 7113 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q3aont9o) |
| mipnerf360 | garden | 0.002 | 26.306 | 0.7843 | 0.2596 | 4.418 | 26.763 | 5.539 | -0.457 | -20.2% | 2.52%、一時：16Kで回復 | 16073 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ziqgnmb7) |
| mipnerf360 | garden | 0.004 | 25.603 | 0.7377 | 0.3213 | 2.358 | 26.014 | 2.877 | -0.411 | -18.0% | 4.87%、一時：11.5Kで回復 | 7076 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/c5uhwqki) |
| mipnerf360 | garden | 0.008 | 25.241 | 0.7122 | 0.3491 | 1.491 | 25.173 | 1.453 | +0.068 | +2.6% | 5.68%、一時：12.5Kで回復 | 7226 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jxfx0wuu) |
| mipnerf360 | kitchen | 0.0006 | 31.780 | 0.9280 | 0.1278 | 5.930 | 31.986 | 6.725 | -0.206 | -11.8% | 2.10%、一時：16Kで回復 | 4353 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a5d6blei) |
| mipnerf360 | room | 0.0006 | 32.131 | 0.9259 | 0.2051 | 3.991 | 32.484 | 4.556 | -0.354 | -12.4% | 2.42%、一時：13.5Kで回復 | 3779 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/63dya36o) |
| mipnerf360 | room | 0.001 | 32.019 | 0.9227 | 0.2141 | 3.170 | 32.340 | 3.675 | -0.322 | -13.8% | 2.29%、一時：20.5Kで回復 | 3741 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r8yco9sj) |
| mipnerf360 | room | 0.002 | 31.835 | 0.9151 | 0.2340 | 2.080 | 32.116 | 2.470 | -0.282 | -15.8% | 3.27%、一時：19Kで回復 | 7472 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2n8vn33e) |
| mipnerf360 | room | 0.004 | 31.302 | 0.9036 | 0.2599 | 1.211 | 31.680 | 1.544 | -0.378 | -21.6% | 5.30%、一時：14.5Kで回復 | 3944 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gu2gcxy2) |
| mipnerf360 | room | 0.008 | 30.753 | 0.8913 | 0.2844 | 0.749 | 31.122 | 1.021 | -0.369 | -26.7% | 3.35%、一時：15Kで回復 | 3751 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4e99mboz) |

### シーン別BD（論文QAT値を基準、PCHIP、2点以上の共通区間）

| dataset | scene | 点数 | BD-rate | BD-PSNR |
|---|---|---|---|---|
| deep_blending | drjohnson | 5 | +14.43% | -0.10 dB |
| deep_blending | playroom | 5 | +16.99% | -0.07 dB |
| mipnerf360 | bicycle | 5 | +31.29% | -0.08 dB |
| mipnerf360 | bonsai | 5 | +2.33% | -0.04 dB |
| mipnerf360 | counter | 5 | -1.00% | +0.01 dB |
| mipnerf360 | flowers | 5 | +6.43% | -0.01 dB |
| mipnerf360 | garden | 5 | +14.59% | -0.14 dB |
| mipnerf360 | room | 5 | +16.07% | -0.15 dB |

### データセット平均（全シーンが揃ったλのみ）

| dataset | λ | シーン数 | PSNR | MiB | 論文PSNR | 論文MiB |
|---|---|---|---|---|---|---|
| deep_blending | 0.001 | 2 | 30.528 | 3.233 | 30.616 | 3.421 |
| deep_blending | 0.002 | 2 | 30.514 | 2.272 | 30.572 | 2.447 |
| deep_blending | 0.004 | 2 | 30.230 | 1.582 | 30.346 | 1.646 |
| deep_blending | 0.008 | 2 | 29.899 | 1.060 | 30.037 | 1.038 |
| deep_blending | 0.016 | 2 | 29.338 | 0.655 | 29.405 | 0.708 |

### bitstream構成（ledger、全体に対する%）

| dataset | scene | λ | 座標 | latent | 特徴 | offset | mask | 位置スケール | Gauss.スケール | モデル+メタ | 特徴+offset |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deep_blending | drjohnson | 0.001 | 5.4 | 3.3 | 48.9 | 27.2 | 2.5 | 3.8 | 7.9 | 1.0 | 76.1 |
| deep_blending | drjohnson | 0.002 | 6.9 | 3.8 | 44.0 | 27.8 | 3.0 | 4.2 | 8.9 | 1.5 | 71.8 |
| deep_blending | drjohnson | 0.004 | 9.1 | 4.2 | 35.8 | 29.9 | 3.8 | 4.8 | 10.2 | 2.2 | 65.7 |
| deep_blending | drjohnson | 0.008 | 12.0 | 3.6 | 26.9 | 30.9 | 4.9 | 5.6 | 12.7 | 3.4 | 57.8 |
| deep_blending | drjohnson | 0.016 | 17.3 | 7.6 | 15.2 | 28.2 | 6.6 | 6.5 | 13.5 | 5.1 | 43.3 |
| deep_blending | playroom | 0.001 | 5.9 | 3.9 | 48.4 | 26.3 | 2.6 | 3.7 | 7.9 | 1.3 | 74.7 |
| deep_blending | playroom | 0.002 | 7.6 | 5.2 | 41.5 | 27.6 | 3.2 | 4.1 | 9.0 | 1.8 | 69.1 |
| deep_blending | playroom | 0.004 | 8.4 | 0.0 | 47.3 | 25.2 | 3.3 | 4.2 | 9.3 | 2.5 | 72.4 |
| deep_blending | playroom | 0.008 | 11.6 | 0.0 | 38.0 | 26.1 | 4.5 | 5.1 | 11.1 | 3.6 | 64.1 |
| deep_blending | playroom | 0.016 | 17.4 | 8.2 | 17.4 | 24.9 | 6.4 | 5.9 | 13.4 | 6.3 | 42.3 |
| mipnerf360 | bicycle | 0.0006 | 6.5 | 2.1 | 55.6 | 21.2 | 2.3 | 3.9 | 8.1 | 0.3 | 76.8 |
| mipnerf360 | bicycle | 0.001 | 8.0 | 3.2 | 51.0 | 21.2 | 2.5 | 4.3 | 9.2 | 0.5 | 72.2 |
| mipnerf360 | bicycle | 0.002 | 10.7 | 4.0 | 47.2 | 20.0 | 2.6 | 4.7 | 10.0 | 0.9 | 67.2 |
| mipnerf360 | bicycle | 0.004 | 15.0 | 5.9 | 37.8 | 19.6 | 3.4 | 5.1 | 11.4 | 1.7 | 57.4 |
| mipnerf360 | bicycle | 0.008 | 25.6 | 10.1 | 19.6 | 19.7 | 5.0 | 5.6 | 12.2 | 2.2 | 39.2 |
| mipnerf360 | bonsai | 0.0006 | 8.2 | 3.1 | 54.8 | 18.9 | 1.7 | 3.8 | 8.8 | 0.8 | 73.7 |
| mipnerf360 | bonsai | 0.001 | 9.7 | 3.1 | 51.7 | 19.2 | 1.8 | 4.1 | 9.4 | 1.0 | 70.9 |
| mipnerf360 | bonsai | 0.002 | 12.4 | 4.2 | 45.1 | 19.8 | 2.1 | 4.5 | 10.3 | 1.4 | 64.9 |
| mipnerf360 | bonsai | 0.004 | 15.9 | 5.3 | 38.2 | 20.1 | 2.6 | 4.7 | 11.1 | 2.1 | 58.3 |
| mipnerf360 | bonsai | 0.008 | 18.5 | 6.4 | 32.6 | 18.6 | 2.8 | 4.9 | 12.4 | 3.8 | 51.2 |
| mipnerf360 | counter | 0.0006 | 5.5 | 2.0 | 59.3 | 20.2 | 1.9 | 3.1 | 7.3 | 0.7 | 79.5 |
| mipnerf360 | counter | 0.001 | 6.2 | 1.8 | 58.7 | 19.7 | 2.0 | 3.2 | 7.6 | 0.8 | 78.4 |
| mipnerf360 | counter | 0.002 | 7.3 | 2.0 | 57.6 | 18.4 | 2.2 | 3.4 | 8.0 | 1.2 | 76.0 |
| mipnerf360 | counter | 0.004 | 9.2 | 2.8 | 53.1 | 18.0 | 2.5 | 3.7 | 8.9 | 1.9 | 71.0 |
| mipnerf360 | counter | 0.008 | 11.5 | 3.5 | 48.5 | 16.5 | 2.8 | 4.0 | 9.8 | 3.4 | 65.0 |
| mipnerf360 | flowers | 0.0006 | 5.3 | 1.7 | 54.8 | 24.5 | 2.7 | 3.4 | 7.2 | 0.4 | 79.3 |
| mipnerf360 | flowers | 0.001 | 6.1 | 2.0 | 53.2 | 24.3 | 2.9 | 3.6 | 7.5 | 0.5 | 77.4 |
| mipnerf360 | flowers | 0.002 | 8.4 | 1.9 | 47.4 | 24.5 | 3.6 | 4.4 | 9.1 | 0.8 | 71.8 |
| mipnerf360 | flowers | 0.004 | 9.9 | 2.9 | 44.9 | 23.1 | 3.7 | 4.6 | 9.6 | 1.3 | 68.0 |
| mipnerf360 | flowers | 0.008 | 15.5 | 4.8 | 34.7 | 22.2 | 5.6 | 4.7 | 10.5 | 2.0 | 56.9 |
| mipnerf360 | garden | 0.0006 | 5.6 | 1.5 | 55.6 | 23.8 | 2.8 | 3.3 | 7.0 | 0.3 | 79.5 |
| mipnerf360 | garden | 0.001 | 6.7 | 2.0 | 54.7 | 22.3 | 2.9 | 3.5 | 7.5 | 0.5 | 77.0 |
| mipnerf360 | garden | 0.002 | 8.7 | 2.5 | 52.3 | 19.9 | 3.1 | 3.9 | 8.7 | 0.8 | 72.2 |
| mipnerf360 | garden | 0.004 | 12.7 | 4.9 | 41.3 | 20.0 | 3.6 | 4.8 | 11.2 | 1.6 | 61.3 |
| mipnerf360 | garden | 0.008 | 18.0 | 5.7 | 29.2 | 21.5 | 4.8 | 5.4 | 12.9 | 2.5 | 50.7 |
| mipnerf360 | kitchen | 0.0006 | 5.6 | 2.1 | 59.0 | 20.6 | 1.7 | 3.1 | 7.4 | 0.6 | 79.5 |
| mipnerf360 | room | 0.0006 | 6.9 | 2.4 | 54.6 | 21.5 | 1.8 | 3.6 | 8.3 | 0.9 | 76.1 |
| mipnerf360 | room | 0.001 | 7.7 | 2.3 | 53.2 | 21.3 | 2.0 | 3.8 | 8.6 | 1.2 | 74.5 |
| mipnerf360 | room | 0.002 | 9.7 | 3.3 | 47.5 | 21.7 | 2.3 | 4.2 | 9.5 | 1.8 | 69.2 |
| mipnerf360 | room | 0.004 | 12.4 | 5.3 | 39.1 | 22.0 | 2.9 | 4.5 | 10.7 | 3.1 | 61.2 |
| mipnerf360 | room | 0.008 | 15.0 | 3.3 | 34.9 | 21.6 | 3.4 | 5.0 | 11.7 | 5.0 | 56.5 |
<!-- results:end -->
