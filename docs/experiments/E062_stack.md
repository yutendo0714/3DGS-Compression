# E062：学習を変えない符号化の重ね合わせ（E056・E057・E059 ＋ E060）— 足し合わせの記述

- 作成：2026-12-07 04:02 / 状態：準備（記述。判定はしない）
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

## 結論

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.stack` が自動生成。記述）

runの数：0/18

| シーン | λ | seed | L | mask | O3：PSNR / B | side：PSNR / B | stack：PSNR / B | stack − side：PSNR / サイズ | E060：ReCo-P − O3：PSNR / サイズ | 同じビット：ReCo-P/s / 特徴も数を読む形 | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

- 読み：18本が揃ってから。
<!-- results:end -->
