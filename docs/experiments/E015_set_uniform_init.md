# E015：Set-T の対称性の崩し — offsetの初期値をanchorのセルの中にばらけさせる

- 作成：2026-11-09 02:31（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（2026-11-09 08:20、G15a不成立 → 段階Bは回さない）
- W&B：group `E015`
- 位置付け：[E014](E014_set_training.md)の次の一手。E014の途中経過では、slotの詰め直し（Setの符号化側）は予想どおりに効いた。一方で、slot無しのrendererの画質が足りず、その原因の候補がoffsetの初期化にあると分かった。その候補だけを変える。

## 背景（E014の途中の診断。E014の判定前の記述で、E014の規則には影響しない）

E014の9/12 runと、slot無しのScaffold-GS 15K（`outputs/scaffold15k_set`）から分かったこと：

- **符号化側**（同じλでのS2 vs S1、seed 0のS1と、S2の2 seedの比較）：
  - maskのstreamが約65%減った（λ=0.016で37,250 B → 12,657 B・13,025 B）。
  - offsetのstreamも2〜5%減った。
  - この2つで全体の3.7%（λ=0.001）〜5.6%（λ=0.016）。E010の上限（2.6〜6.1%）とほぼ同じ大きさ。
- **renderer側**：
  - slot無しのScaffold-GS 15Kは、テストPSNR 30.138 dB・97,177 anchorsだった（公式は31.044 dB・222,434）。
  - コーデックの段でも、同じレートで公式floatより0.2〜0.5 dB低い。符号化側の得を打ち消している。
- **潰れたanchor**：
  - slot無しのScaffold-GS 15Kでは、**21.3%のanchorで、10個のoffsetがすべて互いに0.05以内**（COSAの等方offset単位）だった。公式は0.0%。
  - slotで共有するヘッドは、同じoffsetからは同じGaussianを出す。したがって、これらのanchorは実質1個のGaussianしか持たない。
  - 他のanchorは、ほぼ10個とも異なる（10個が異なるanchorが66%）。分布は二峰になっている。
- **試験PSNRの不安定さ**：
  - slot無しの系は、5Kごとのテスト評価で±0.3〜0.5 dB上下する。公式floatは±0.15 dB程度。
  - 1本（S2、seed 0、λ=0.001）は、25Kの30.62 dBから30Kで28.32 dBへ落ちた。訓練の損失は正常で、2つのテスト視点が約22 dBまで崩れていた。

**原因の仮説**：
- Scaffold-GSは、offsetを0で初期化する。初期のanchorも、成長で加わるanchorも同じ（`scaffold/model.py`の`create_from_pcd`と`anchor_growing`）。
- 公式のrendererは、slotごとに別のMLP出力を持つ。そのため、offsetが同じ0でもGaussianは区別できる。
- slot無しの共有ヘッドでは、1つのanchorの10個が同じ入力から出発し、まったく同じGaussianになる。
- α合成の順序のせいで勾配の大きさは違うが、Adamは大きさを正規化する。そのため、更新はほぼ同じになり、対称性が崩れにくい。崩れなかったanchorが、潰れたまま残る。

## 方法

変更は1つだけ：
- slot無しのScaffold-GSの段で、offsetの初期値を **o_k ~ U[−1/2, 1/2]³**（offsetの単位、つまりanchor自身のセルの中）にする。
- 初期のanchorと、成長で加わる全anchorの両方に適用する（`gsclab.models.scaffold_set`の`set.offset_init=uniform`）。
- 乱数は学習のseedに従う。
- それ以外はE014とまったく同じ：renderer、学習率、予算、コーデックの段、評価。
- 復号器とbitstreamは変わらない。初期値は学習の中だけの話。

実装確認（テスト）：
- uniformでは、初期と成長のoffsetが[−1/2, 1/2]の範囲に入り、同じanchorの中で互いに異なる。
- zerosでは公式どおりすべて0になる。E014の`scaffold15k_set`はこれで再現される。
- `set.*`の指定は、Scaffoldの設定に渡す前に取り除かれる。

### 段階A（関門、1 run）

- slot無し＋uniform初期化のScaffold-GS 15K（playroom、seed 0）→ `outputs/scaffold15k_set_uniform`。
- **G15a（関門）**：テストPSNR ≥ **30.944 dB**（公式31.044 − 0.10 dB）。
- 記述のみ：
  - SSIM・LPIPS、anchor数（公式222,434、E014 97,177）
  - 潰れたanchorの割合（`gsclab.analysis.set_training.collapse_stats`）。機構が働いたかの確認として、1%未満を期待する。判定には使わない。
- G15a不成立なら、段階Bは回さない。残りの差（共有ヘッドの容量、成長の統計など）を、次のノートで扱う。

### 段階B（G15a成立のときだけ、12 run）

- E014と同じ系・λ・seed：
  - S2u：`model.set_renderer=true model.set_canonical_order=true`
  - S1u：`model.set_renderer=true`
  - λ = 0.016、0.004、0.001。seed 0と1。Scaffold-GSの段は段階Aの1本を共有する。
- 投入順：S2u seed 0 → S2u seed 1 → S1u seed 0 → S1u seed 1。
- 基準：O0はE012の3 seed（E014と同じ）。

## 評価と判定基準（事前固定）

- 評価はE012・E014と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS
  - seedの平均で作った3点曲線どうしのBD-rate（PCHIP）
  - seedのブートストラップ（2000回、乱数seed 0）の5〜95パーセンタイル
- **H15（Set-Tは公式COSAより良い）**：S2u vs O0について、H14と同じ3条件をすべて満たす。
  - PSNRのBD-rateが−5%以下
  - そのブートストラップの95パーセンタイルが0未満
  - SSIMとLPIPSのBD-rateがともに0以下
- H15はS2uとO0だけで決まるので、**S2uの6 runが揃った時点で判定する**。
- 外れ値は除外しない（E014と同じ）。
- 分解（記述、判定に使わない）：12 runとE014のS1・S2が揃ってから出す。
  - S1u vs O0（renderer）
  - S2u vs S1u（詰め直し）
  - S1u vs S1、S2u vs S2（初期化の効果）

判定：

- H15成立 → Set-T（uniform初期化）をG3（3シーン×3レート）へ進める。
- H15不成立だが、S2u vs O0の3指標のBD-rateがすべて0以下 → 「小さい改善」と記録する。Orbit-Tとの組み合わせ（対象が重ならない）を、別のノートで設計する。
- それ以外 → この形のSet-Tはno-goと記録する。分解から原因を書く。

## 結論（2026-11-09 11:38）

- **判定：G15a不成立 → 段階Bは回さない**（事前規則）。
  - slot無し＋uniform初期化のScaffold-GS 15K：テストPSNR 29.586 dB（関門30.944 dB）、SSIM 0.8943、LPIPS 0.3044、107,138 anchors（[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1jyrlnp8)）。
- **対称性の崩しは、設計どおりに働いた**：
  - 潰れたanchorは0.0%になった（E014は21.3%）。
  - 異なるoffsetの数の平均は9.90/10になった（E014は7.77/10）。
- **それでも画質は、0初期化（E014、30.138 dB）より0.55 dB低い**。潰れが画質の不足の原因だった、という仮説は否定された。
  - 潰れたanchorは、1個のGaussianで足りる場所でモデルが選んだ形だった可能性がある。
  - 公式でも、異なるoffsetの数は平均5.97/10で、半分近いslotが他のslotと重なっている（公式はslotごとに出力が違うので、重なっても別のGaussianになる）。
- **残る差はanchorの数**：
  - slot無しの2本（E014・E015）は97,177・107,138 anchorsで、公式の222,434の半分にとどまる。
  - Scaffold-GSのanchorの成長は、Gaussianごとの画面上の勾配の蓄積で決まる。そのため、rendererの違いが成長の違いになる。
  - コーデックの段でも、slot無しの系は枝刈り後のanchorが少なかった（E014：同じλで34K〜59K、公式50K〜130K）。
- 次：[E017](E017_set_swap.md)。公式のScaffold-GS 15K（anchorの集合は公式と同じ）から出発し、コーデックの段でrendererを差し替える。
  - 共有ヘッドは、読み込み時に公式のslot MLPから蒸留する（`set_distill_steps`、E014で実装済み）。
  - E014の最初の試みでは、学習開始時の訓練PSNR（19.96 dB）だけを見て、この形を採らなかった。30Kのコーデックの段で回復するかは確かめていなかった。

## 実行メモ

- 2026-11-09 07:19：E014が終わり、段階Aが自動で始まった。
- 07:42：段階Aを止めて、最初からやり直した。
  - 理由：E013の2本と同時に動かすと、GPUメモリが24.5 GB中23.4 GBに達した。E013の2本が3〜6倍遅くなった（gardenは1.36 it/sから0.1〜0.5 it/sへ）。
  - 公式のScaffold-GSの設定は、学習画像をすべてGPUに置く（`data.data_device=cuda`）。やり直しでは`data.data_device=cpu`にした。
  - 画像は各iterationで使うときにGPUへ移すだけ（`scaffold/train.py`の`camera.original_image.to(image.device)`）なので、計算の値は変わらない。
  - 判定基準と方法（初期化、学習の予算、評価）は変えていない。
  - やり直し後のメモリは約20.6 GBで、3本とも元の速度に戻った。
  - 止めたrunの途中の出力は`outputs/scaffold15k_set_uniform/deep_blending/playroom_aborted_20261109T0742`に残した。性能の判断には使わない。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.set_init` が自動生成）

**段階A（Scaffold-GS 15K、playroom、seed 0）**

slot無し＋uniform初期化（E015）：PSNR 29.586、SSIM 0.8943、LPIPS 0.3044、107,138 anchors、潰れたanchor 0.0%（異なるoffsetの数の平均 9.90/10）

slot無し＋0初期化（E014）：PSNR 30.138、SSIM 0.8997、LPIPS 0.2938、97,177 anchors、潰れたanchor 21.3%（異なるoffsetの数の平均 7.77/10）

公式：PSNR 31.044、SSIM 0.9110、LPIPS 0.2625、222,434 anchors、潰れたanchor 0.0%（異なるoffsetの数の平均 5.97/10）

- G15a（テストPSNR ≥ 30.944 dB）：不成立 → 段階Bは回さない

<!-- results:end -->
