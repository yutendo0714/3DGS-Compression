# E062：学習を変えない符号化の重ね合わせ（E056・E057・E059 ＋ E060）— 足し合わせの記述

- 作成：2026-12-07 04:02 / 状態：完了（記述。12-07 04:49）
- 位置付け：
  - [E060](E060_reco_posthoc.md)（ReCo-P、H60成立）の事前の分岐：「E056・E057・E059と重ねたときに、得が足し合わさるかを記述で測る」。
  - 学習を変えない符号化の部品は、4つになった。
    - [E056](E056_mask_head.md)：特徴を先に復号して、maskをheadで符号化する。
    - [E057](E057_geom_context.md)：anchorの座標を文脈で符号化する。
    - [E059](E059_snapped_anchors.md)：セルに1つだけのanchorを中心へ動かし、offsetで補う。
    - E060：ReCo-P。
  - 最終の方法は、これらを1つの容器に重ねたものになる。重ねたときに得が残るかを、ここで確かめる。

## 方法

### 容器（[`gsclab.models.cosa_stack`](../../src/gsclab/models/cosa_stack.py)）

- O3の上に、E057の座標の符号化（E059で動かした座標を含む）、E056のmaskの符号化、ReCo-Pのステップを重ねる。
- E056の形1・2の復号器は、特徴をmaskより先に復号する。そのため、ReCo-Pの特徴の行は、activeなoffsetの数（とその2乗）を読まない（重みを0に固定して合わせる）。この形を「ReCo-P/s」と呼ぶ。
  - offsetとGaussのスケールの行は、E060と同じく、activeなoffsetの数も読む。E056の復号器が復号したmaskを使う。
  - テストで、COSAの順（maskの形0）でも、特徴を先に復号する順（形1・2）でも、復号器が符号器と同じ倍率をbit単位で導くことを確かめた。
- 符号器の手順（[`gsclab.stack_recode`](../../src/gsclab/stack_recode.py)、学習しない）：
  1. 学習済みの状態を読み、E059が選んだL（同じrunの`snap_recode.json`の`chosen`）でanchorを動かす。
  2. 動かした状態で、E060と同じく感度を求め、ReCo-P/sを合わせる。βは、3つのstreamのビットが、動かした後の学習済みの点と同じになるように解く。
  3. 容器を作る（O3の容器にステップとE057の座標 → E056の変換）。

### 測り方

- 対象：E059・E060と同じ、O3の開発用の18本（E023・E039、30,000回）。
- 1本ごとに、次の2つを同じ評価（E060の2段の評価、COSAの`evaluate_views`とbit単位で同じ）にかける。
  - **side**：E059の選んだLの容器（`outputs/E059/.../scene_L<L>.bin`）を、E059の復号器で復号したもの。
  - **stack**：side ＋ ReCo-P/s の容器を、`cosa_stack`の新しい復号器で復号したもの。
- 確認（E060と同じ形）：
  - 復号器が、符号器と同じ倍率を導く。
  - 幾何（動かした座標）・anchor latent・mask・位置のスケールが、sideの復号と同じ。
  - 属性が、anchorごとのステップの半分以内に戻る。
  - 台帳の成分の合計が、容器のサイズと一致する。
- 読み（記述）：
  - stack vs side：18点とseed 1の9点の、同じサイズでの対応のある差（E060と同じ計算）。平均の曲線のBD-rate（PSNR・SSIM・LPIPS）。ReCo-Pの得が、sideの上で残るか。
  - 足し合わせ：stack vs sideの差と、E060のReCo-P vs O3の差（同じrun）を並べる。
  - 合計：stack vs 元のO3（`scene.bin`）のサイズとPSNR。
  - 同じビットでの差（容器を作らない計算）：特徴の行が数を読むhead（E060の形）と、読まないhead（ReCo-P/s）。特徴の行から数を外した損を見る。
- 判定はしない（E060の分岐で、記述で測ると決めた）。

## 実行

- テスト：`tests/test_gsclab.py`の`test_stack_decodes_the_encoder_s_steps_in_both_orders_with_mask_free_feature_factors`（12-07 04:01に通った）。
  - あわせて、E056の既存のテストが、単独で走らせると`scaffold_codec`のimportで落ちることを見つけ、importの順を直した（前からある、テストの順番に依る問題）。
- 本番：tmux `e062p`、[`scripts/analysis/probe_E062.sh`](../../scripts/analysis/probe_E062.sh)（E060と同じ形のprobe、4.5 GB、4スレッド）。

## 経過

- 12-07 04:04〜04:48、18本（tmux `e062p`、1本約2.3分）。全runで確認が通った。

## 結論（2026-12-07 04:49、記述）

- **ReCo-Pの得は、E056・E057・E059の上でもそのまま足し合わさる**。
  - stack vs side：同じサイズでの差は18点で+0.0190 ± 0.0037 dB（17/18が正）、seed 1の9点で+0.0205 ± 0.0046 dB。平均の曲線のBD-rateは、PSNR −2.11%、SSIM −0.64%、LPIPS −0.16%。
  - E060のReCo-P vs O3（同じ18本）は+0.0186 ± 0.0039 dBだった。runごとの差（stack − sideの差から、ReCo-P − O3の差を引いたもの）は、平均+0.0004 dB（標準偏差0.0128）。
- **学習を変えない符号化の4つを重ねた合計は、元のO3に対してPSNRのBD-rate −5.04%**（SSIM −4.06%、LPIPS −3.49%、BD-PSNR +0.0650 dB）。
  - 同じサイズでの差は、18点で+0.0600 ± 0.0069 dB（18/18が正）、seed 1の9点で+0.0572 ± 0.0078 dB。
  - 内訳（平均）：sideはサイズ−3.14%・PSNR ±0.000 dB（E059の値）。stackはサイズ−3.12%・PSNR +0.019 dB。
- 記述：
  - 特徴の行から、activeなoffsetの数を外した損はなかった（同じビットで、ReCo-P/sは+0.0193 dB、特徴の行も数を読む形は+0.0191 dB）。
  - E059のLは、18本すべてで2だった。maskの形は、14本がlogistic、4本がslot_logisticだった。
  - stack − sideのPSNRの差が負のrunは1本だけ（−0.0036 dB）。最大は、bonsai λ0.008 seed 0の+0.0623 dB。
  - sideの評価（2段の評価）は、18本すべてでE059の値と同じだった。
- 最終の方法の、学習を変えない部分は、この容器（`gsclab.models.cosa_stack`）にする。学習を変える部分（O3、Aの段、共有の幾何の符号器など）の上に、この形で重ねる。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.stack` が自動生成。記述）

runの数：18/18

| シーン | λ | seed | L | mask | O3：PSNR / B | side：PSNR / B | stack：PSNR / B | stack − side：PSNR / サイズ | E060：ReCo-P − O3：PSNR / サイズ | 同じビット：ReCo-P/s / 特徴も数を読む形 | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 2 | logistic | 29.834 / 5,579,654 | 29.834 / 5,445,074 | 29.840 / 5,445,498 | +0.0053 / +0.008% | +0.0023 / +0.008% | +0.0053 / +0.0043 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/he9tsldg) |
| counter | 0.002 | 0 | 2 | logistic | 29.412 / 3,110,340 | 29.413 / 3,019,503 | 29.429 / 3,019,934 | +0.0161 / +0.014% | +0.0181 / +0.014% | +0.0161 / +0.0153 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6vs43shy) |
| counter | 0.008 | 0 | 2 | logistic | 27.766 / 1,091,745 | 27.767 / 1,054,473 | 27.782 / 1,054,898 | +0.0149 / +0.040% | +0.0161 / +0.038% | +0.0149 / +0.0142 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/smumkdvx) |
| kitchen | 0.0006 | 0 | 2 | logistic | 31.788 / 5,984,952 | 31.788 / 5,865,763 | 31.804 / 5,866,192 | +0.0155 / +0.007% | +0.0152 / +0.007% | +0.0155 / +0.0178 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cj3f5b4y) |
| kitchen | 0.002 | 0 | 2 | logistic | 31.180 / 2,954,930 | 31.185 / 2,873,550 | 31.199 / 2,873,991 | +0.0140 / +0.015% | +0.0220 / +0.014% | +0.0140 / +0.0074 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mcgm2uab) |
| kitchen | 0.008 | 0 | 2 | slot_logistic | 29.370 / 978,273 | 29.375 / 939,106 | 29.387 / 939,536 | +0.0123 / +0.046% | +0.0171 / +0.043% | +0.0123 / +0.0109 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/asrp2cgw) |
| bonsai | 0.0006 | 0 | 2 | logistic | 33.015 / 4,874,998 | 33.025 / 4,722,117 | 33.021 / 4,722,574 | -0.0036 / +0.010% | +0.0236 / +0.008% | -0.0036 / +0.0104 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uczhj20s) |
| bonsai | 0.002 | 0 | 2 | logistic | 32.349 / 2,509,076 | 32.343 / 2,419,815 | 32.368 / 2,420,241 | +0.0245 / +0.018% | -0.0011 / +0.016% | +0.0245 / +0.0135 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/03gudbca) |
| bonsai | 0.008 | 0 | 2 | slot_logistic | 30.413 / 950,289 | 30.413 / 913,049 | 30.475 / 913,483 | +0.0623 / +0.048% | +0.0449 / +0.044% | +0.0623 / +0.0398 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1k7tdx99) |
| counter | 0.0006 | 1 | 2 | logistic | 29.859 / 5,577,109 | 29.859 / 5,444,354 | 29.872 / 5,444,780 | +0.0130 / +0.008% | +0.0137 / +0.007% | +0.0130 / +0.0172 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o9k4nsue) |
| counter | 0.002 | 1 | 2 | logistic | 29.484 / 3,081,429 | 29.482 / 2,989,192 | 29.503 / 2,989,624 | +0.0216 / +0.014% | +0.0145 / +0.014% | +0.0216 / +0.0151 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h9moxyom) |
| counter | 0.008 | 1 | 2 | logistic | 28.362 / 1,076,326 | 28.360 / 1,033,410 | 28.361 / 1,033,826 | +0.0007 / +0.040% | -0.0053 / +0.039% | +0.0007 / -0.0085 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ynluuviq) |
| kitchen | 0.0006 | 1 | 2 | logistic | 31.647 / 5,992,730 | 31.653 / 5,872,337 | 31.664 / 5,872,773 | +0.0109 / +0.007% | +0.0199 / +0.007% | +0.0109 / +0.0118 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/djx1hihm) |
| kitchen | 0.002 | 1 | 2 | logistic | 31.029 / 2,954,937 | 31.015 / 2,874,347 | 31.048 / 2,874,781 | +0.0329 / +0.015% | +0.0372 / +0.014% | +0.0329 / +0.0488 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8mibgqe9) |
| kitchen | 0.008 | 1 | 2 | slot_logistic | 29.420 / 958,150 | 29.426 / 920,173 | 29.449 / 920,595 | +0.0236 / +0.046% | +0.0137 / +0.045% | +0.0236 / +0.0040 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8qlvgg9x) |
| bonsai | 0.0006 | 1 | 2 | logistic | 33.034 / 4,872,981 | 33.040 / 4,723,447 | 33.057 / 4,723,839 | +0.0170 / +0.008% | +0.0329 / +0.008% | +0.0170 / +0.0290 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7zl4qg31) |
| bonsai | 0.002 | 1 | 2 | logistic | 32.303 / 2,512,366 | 32.290 / 2,412,068 | 32.339 / 2,412,469 | +0.0491 / +0.017% | +0.0580 / +0.016% | +0.0491 / +0.0610 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mhmc39bq) |
| bonsai | 0.008 | 1 | 2 | slot_logistic | 30.539 / 957,644 | 30.536 / 926,507 | 30.554 / 926,922 | +0.0179 / +0.045% | -0.0020 / +0.043% | +0.0179 / +0.0318 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5mpqvc82) |

- stack vs side（同じサイズでの差）：18点 +0.0190 ± 0.0037 dB（17/18が正、drop-oneの最小 +0.0165）、seed 1の9点 +0.0205 ± 0.0046 dB（drop-oneの最小 +0.0169）。平均の曲線のBD-rate：PSNR -2.11%、SSIM -0.64%、LPIPS -0.16%、BD-PSNR +0.0241 dB
- 足し合わせ：E060のReCo-P vs O3は同じ18本で+0.0186 ± 0.0039 dB。stack vs sideとの差（runごと）は平均+0.0004 dB（標準偏差0.0128）
- 合計（stack vs 元のO3）：同じサイズでの差：18点 +0.0600 ± 0.0069 dB（18/18が正、drop-oneの最小 +0.0552）、seed 1の9点 +0.0572 ± 0.0078 dB（drop-oneの最小 +0.0524）。平均の曲線のBD-rate：PSNR -5.04%、SSIM -4.06%、LPIPS -3.49%、BD-PSNR +0.0650 dB
- 記述：同じビットでの差の平均は、ReCo-P/s +0.0193 dB、特徴の行も数を読む形 +0.0191 dB、理想w(0.5) +0.0411 dB。sideの評価がE059の値と同じrun：18/18。全runの確認：OK
<!-- results:end -->
