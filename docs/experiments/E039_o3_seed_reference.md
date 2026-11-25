# E039：新テーマの予備実験の物差しの誤差 — 開発用の3シーンで、O3（Orbit-T）をseedだけ変えて学習し直す（記述のみ、判定なし）

- 作成：2026-11-22 13:39（目的と測り方は結果を見る前に固定） / 状態：事前登録
- 位置付け：
  - 新テーマの予備実験（[E033](E033_dict_context.md)・[E037](E037_feature_slices.md)・[E038](E038_shared_render_codec.md)）は、どれも開発用の3シーン（counter・kitchen・bonsai）× 3レート × seed 0で、E023のO3（seed 0）と比べ、3シーンの平均曲線のBD-rateで−1%などの基準で判定する。
  - seedだけを変えた差は小さくない。[E013](E013_orbit_g3.md)の2 seed（garden・room・drjohnson）では、同じ系・同じλのseed 0とseed 1の差は、PSNRで±0.03〜0.08 dB（最大0.22 dB）、サイズで±0.2〜3%だった。0.05 dBは、この範囲の傾きで約3%のレートにあたる。
  - E033の最初の点（counter λ0.002、OD vs O3：サイズ−0.70%、PSNR +0.055 dB）も、この範囲に入る。
  - 予備実験の判定基準は変えない（事前登録のまま）。この実験は、同じ物差しで「何も変えないときの差」（O3 seed 1 vs O3 seed 0のBD-rate）を測り、予備実験の数字を読むときの参照にする。
- 判定はしない（記述のみ）。

## 方法

- 系：O3（E023と同じ設定：`gsclab.models.cosa_orbit`、`model.orbit_rotation=true model.orbit_channel_steps=true`）、**seed 1**。
- シーン：counter・kitchen・bonsai。λ = 0.0006、0.002、0.008。9 run。公式のScaffold-GS 15K（seed 0のもの）から始める（E023と同じ。seedは符号化の段だけ変わる）。
- 測るもの：
  - O3 seed 1 vs O3 seed 0の、3シーンの平均曲線のBD-rate（PSNR・SSIM・LPIPS）と、シーンごとのBD-rate。予備実験のBD-rateと同じ関数で計算する。
  - 同じλでの、サイズとPSNRの差。
  - あわせて、予備実験の系がseed 0と比べてどれだけ動いたかを、このnullの差の大きさと並べて書く（それぞれのノートの記述の欄）。
  - 同じλでの、latentのチャネルごとのバイトと、潰れたチャネル（1 KB未満）の数、特徴のstreamの差（2026-11-23 08:48に足した記述。E039のrunはまだない）。E033では、特徴のstreamの差が、使われるlatentのチャネルの数の差とそろって動いた。seedだけを変えても同じことが起きるかを見る。

## 実行

- E033のキューが終わった後に、同じGPUの枠で1本ずつ回す（`scripts/train/queue_E039.sh`。`gsclab.gpuroom`で空きを確かめて予約し、`GSCLAB_GPU_FRACTION`で上限をかける）。

## 経過

- 2026-11-23 04:38（E039のrunはまだない）、seed 2を足した（ユーザーの指示による実験の方針、[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §6）。O3のseedを3つ（0・1・2）にして、seedだけの差を、3つの組（1 vs 0、2 vs 0、2 vs 1）で測る。E043の参照にもなる。
  - 系・シーン・λ・測るものは同じ。新規はseed 1の9 runとseed 2の9 run。seed 1をすべて回してからseed 2。
- 2026-11-23 04:52（E039のrunはまだない）、ユーザーの指示でseedを2つ（0・1）に戻した。新規はseed 1の9 runだけ（最初の事前登録のとおり）。[E043](E043_two_seeds.md)の2 seedの読み直しの参照になる。
- 2026-11-23 08:38（E039のrunはまだない）、GPUの順番を、軸の組（E041、E045、E043のa の後）に上げた。O3のseed 1は、軸の本体のH41（PD vs O3）を2 seedで判定するのに要る。E033のキューの後に始める条件は変えない。
- 2026-11-23 08:50（E039のrunはまだない）、記述の見込みを、runを見る前に書いておく（判定ではない）。
  - E013の既存の27組（drjohnson・garden・room × 3レート × O0・O1・O3、seed 0と1。[`latent_seeds`](../../src/gsclab/analysis/latent_seeds.py)）では、seed 1が使うlatentのチャネルの数は、27組すべてでseed 0以上だった（同じ12組、1つ多い10組、2つ多い5組）。
  - 1つ多いとき、平均で特徴−52.7 KB・latent +66.8 KB・サイズ−0.37%・PSNR −0.013 dB。2つ多いとき、特徴−79.8 KB・latent +93.4 KB・サイズ−0.18%・PSNR −0.027 dB。streamの間でバイトが移り、合計はほぼ相殺する。
  - latentは0で初期化される（COSAの`scaffold_codec/model.py`）。どのチャネルが潰れるかには、latentを読むネットワークのseedごとの初期値と、学習の軌道の小さな違いが効いていると考えられる（確かめていない）。
  - 見込み：counter・kitchen・bonsaiのO3でも、seed 1はseed 0以上のチャネルを使う点が多い。外れても判定はない（記述のみ）。
- 2026-11-24 16:51、1本目（counter λ0.002）を始めた（7.8 GB。E041のキューが終わって空いた分）。
- 18:08ごろ、マシンが止まり、1本目は58%（17,461回）で切れた（[研究ログ](../research_log/2026-11-25_outage_and_shared_prior_verdict.md)）。
  - 11-25 03:30に立ち上がった。切れたrunのlogを`logs/failed_runs/E039/`（gitの外）に残し、出力のフォルダを消した（このキューは、途中で止まったrunを自分では片付けない）。
- 11-25 03:37、キューを入れ直し、1本目を初めからやり直し始めた（7.8 GB）。
- 05:54、1本目が終わった（学習2.20時間、最大のGPUメモリ4.45 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9p2cpjbf)）。seed 0（E023）との比べ（記述）：
  - PSNRは+0.071 dB、サイズは−0.93%（3.081 MB vs 3.110 MB）。
  - latent：seed 1は4チャネルすべてを使い、seed 0は2チャネルが潰れていた（2 → 0）。特徴は−116.5 KB、latentは+74.4 KB。上の見込み（seed 1はseed 0以上のチャネルを使う）と合う。
  - O3のこの点は、seedだけで、PSNRが0.07 dB、サイズが0.9%動く。E041のPD（seed 0）は、O3のseed 0に対して+0.053 dB・+1.14%、seed 1に対して−0.018 dB・+2.09%。
- 05:56、空いた分は、順番が上のE043のpart a（PDのseed 1）に渡った。E039の2本目（kitchen λ0.002）は、順番を待つ。

## 結果

（揃ってから）

<!-- results:start -->
### 集計（`python -m gsclab.analysis.o3_seed_reference` が自動生成。O3 seed 1：1/9 run）

| シーン | λ | seed 0：PSNR / MB | seed 1：PSNR / MB | サイズ s1/s0 − 1 | ΔPSNR s1 − s0 dB |
|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 5.580 | — | — | — |
| counter | 0.002 | 29.412 / 3.110 | 29.484 / 3.081 | -0.93% | +0.071 |
| counter | 0.008 | 27.766 / 1.092 | — | — | — |
| kitchen | 0.0006 | 31.788 / 5.985 | — | — | — |
| kitchen | 0.002 | 31.180 / 2.955 | — | — | — |
| kitchen | 0.008 | 29.370 / 0.978 | — | — | — |
| bonsai | 0.0006 | 33.015 / 4.875 | — | — | — |
| bonsai | 0.002 | 32.349 / 2.509 | — | — | — |
| bonsai | 0.008 | 30.413 / 0.950 | — | — | — |

- BD-rate：seed 1の9 runが揃ってから

latentのチャネル（記述。潰れたチャネル：1 KB未満）：

| シーン | λ | seed 0のlatent（KB、ch 0〜3） | seed 1 | 潰れたch s0 → s1 | 特徴の差 s1 − s0（KB） |
|---|---|---|---|---|---|
| counter | 0.002 | 46.7 · 0.04 · 0.04 · 44.3 | 53.8 · 40.9 · 42.2 · 28.7 | 2 → 0 | -116.5 |

<!-- results:end -->
