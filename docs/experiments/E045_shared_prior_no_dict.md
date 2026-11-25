# E045：外部の辞書の効き目を分ける — E041と同じ共有の確率モデルを、辞書なしで学ぶ（P6、2 seed）

- 作成：2026-11-23 05:55（目的・仮説・判定基準は結果を見る前に固定） / 状態：事前登録
- 位置付け：
  - 新テーマの軸（DCAEのように、外部の辞書を符号器と復号器に持たせ、コンテクストモデルを豊かにする）の本体は[E041](E041_shared_prior.md)（PD）である。DL3DVで学んだ確率モデルと辞書を固定し、送らずに使う。
  - E041はPDをO3と比べる。PDに得が出ても、それが**辞書**から来たのか、確率モデルを**送らずに済んだ分**（37 KB）から来たのかは、分けられない。
  - この実験は、同じ共有の確率モデルを辞書なしで学び（P）、PDと比べる。違いは辞書だけなので、外部の辞書がコンテクストモデルを豊かにするかを、直接に確かめられる。
  - 2026-11-23の実験の方針（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §6）により、E041の判定に関係なく回す。2 seedで判定する。
  - E041の結果はまだない（共有の部品を学ぶ段の途中）。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

- E041と同じ（モデル、共有する部品とシーンごとの部品、共有の部品を学ぶ段の設定、開発用のシーンの設定）。違いは`model.dict_entries=0`だけ。
  - 共有する部品は、辞書のブロックを除く18,560個（E041の28,121個から辞書の9,561個を引いたもの）。シーンごとに送る部品は、E041と同じ944個（1,888 B）。
  - 共有の部品を学ぶ段：E041と同じDL3DVの6シーン、同じ公式のScaffold-GS 15K（E041が学んだもの）、同じλの割り当て（0.0006・0.002・0.008を繰り返す）、30,000回、seed 0。
- 系：

  | 系 | 中身 | run |
  |---|---|---|
  | O3 | Orbit-T（シーンごとの確率モデルを送る） | E023（seed 0）、[E039](E039_o3_seed_reference.md)（seed 1） |
  | PD | 共有の確率モデル＋辞書（128項目）、送らない | E041（seed 0）、[E043](E043_two_seeds.md)（seed 1） |
  | **P** | 共有の確率モデル（辞書なし）、送らない。`--variant shared_prior`、`model.orbit_linear=true model.dict_entries=0 model.shared_prior=<P6>` | **新規**：3シーン × 3レート × seed 0・1 = 18 run |

- seedは符号化の段だけを変える（E043と同じ）。共有の部品を学ぶ段はseed 0。
- 試運転（キューの最初）：E041の試運転と同じ形（DL3DVの2シーン・解像度1/4で共有の部品を600回学ぶ → counterの解像度1/4のP）。台帳と`decode_check`が通ることを確かめる。

## 判定基準（事前固定）

- 指標は、E041と同じ：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。2 seedの平均曲線（各点を2 seedで平均）で判定する（§6）。
- **H45**：PD vs Pで、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0（外部の辞書の効き目。E037のH37-Dと同じ幅）。
- 判定は、PDとPの18 runずつ（2 seed × 9）が揃った時点で行う。外れ値は除外しない。

判定：

- 成立 → 「シーンをまたいで学んだ外部の辞書は、共有の確率モデルの文脈を豊かにする」と記録する。辞書の大きさ（送らないので費用はない）と、学ぶデータの量の実験へ進む。
- 不成立 → 記述の数字（辞書の使われ方、streamごとのバイト、latentのチャネルの使い方）で、どこで効かなかったかを分けて記録する。外部の辞書の軸は閉じない：学ぶデータを増やす、辞書の問い合わせを共通の空間の量（復号済みの物理量・特徴）にする、などを次に設計する。

記述（判定に使わない）：

- P vs O3（2 seed）：送らない共有の確率モデルだけの効き目。PD vs O3はE041・E043。
- seedごと・シーンごとのBD-rate、同じλでのサイズとPSNRの差、streamごとのバイト。
- 共有の部品を学ぶ段の、DL3DVの各シーンの結果（PDの学習と並べる）。
- PDのrunの辞書の使われ方（[`gsclab.probes.dict_usage`](../../src/gsclab/probes/dict_usage.py)：実質の項目の数、上位に集まる割合、文脈に足す大きさ）。

## 実行

- tmux `e045`、[`scripts/train/queue_E045.sh`](../../scripts/train/queue_E045.sh)：試運転（[`trial_E045.sh`](../../scripts/train/trial_E045.sh)）→ 共有の部品を学ぶ段（7.0 GB、落ちたら9.0 GB。E041のピークは4.9 GiB）→ DL3DVの各シーンの台帳と`decode_check` → 開発用のseed 0の9 run → seed 1の9 run（λ0.002、0.008、0.0006の順。各O3の見積もり＋1 GB、落ちたら+1.5 GB）。
- 順番は[`configs/gpu_order.txt`](../../configs/gpu_order.txt)。

## 経過

- 05:57〜06:03、試運転を短いprobeとして先に回した（上限2.8 GB）。
  - 辞書なしの共有の部品を学ぶ部分（DL3DVの2シーン・解像度1/4・600回）は通った（ピーク0.64 GiB）。
  - counterのP（解像度1/4）は、上限2.8 GBでメモリが足りずに止まった（2.73 GiBを確保したところ）。E041の試運転は、同じ形を4 GBで通している。
  - 残り（counterのPと、台帳・`decode_check`）は、キューが自分の順番で4 GBでやり直す（共有の部品の学習の結果はそのまま使う）。
- 06:03、キューを入れた（tmux `e045`）。
- 15:06〜15:12、キューが自分の順番（E033の後）で試運転をやり直し、通った（4 GB）。
  - DL3DVの2シーン（074b65・43975f）とcounterの解像度1/4で、台帳（成分の合計が`scene.bin`の実バイトと一致：1,342,305 B・1,208,433 B・8,967,784 B）と`decode_check`が通った。
  - シーンごとに送る確率モデルの部分は、どれも1,888 B（E041と同じ944個。共有の部品は送らない）。
  - 次の共有の部品を学ぶ段（7.0 GB）は、GPUの空きを待つ。
- 16:01、共有の部品を学ぶ段（P6、30,000回）を始めた（7.0 GB。E041の学ぶ段の最後の約1,500回と重なる）。
- 11-24 00:58、共有の部品を学ぶ段が終わった（8.87時間、最大のGPUメモリ4.07 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jhus4lbq)）。
  - E041のPD6の学ぶ段は、10.56時間、最大4.91 GiB（辞書の注意の分）。
  - DL3DVの6シーンで、台帳と`decode_check`が通った（01:01）。送る確率モデルは、どれも1,888 B。
  - 学ぶ段の6シーンでの、PD6との比べ（記述。学んだシーンそのものの値）：PSNRの差（P6 − PD6）は−0.113〜+0.111 dBで、6シーン中4シーンでP6が高い。サイズの差は−0.4%〜+0.7%。学んだシーンの上では、辞書のありなしの差ははっきりしない。表は下の「共有の部品を学ぶ段」。
  - この学ぶ段は、19:06のRAMの変更（評価の視点をuint8で持つ）より前に始まったので、前のコードで回った（数値は同じ）。
  - 開発用のrun（seed 0の9本、seed 1の9本）が、続けて始まる。
- 01:01、開発用の1本目（counter λ0.002、seed 0）を始めた（7.8 GB）。
- 03:16、1本目が終わった（学習2.19時間、最大のGPUメモリ4.44 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f5m2jqd1)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：29.455 dB / 3.128 MB。PD（E041）：29.465 dB / 3.146 MB。PDはPより、PSNRが+0.010 dB、サイズが+0.56%。
  - streamの差（PD − P）：特徴は+13.1 KB、Gaussのスケールは+11.7 KB、offsetは+6.1 KB、latentは−15.7 KB。
  - latent：Pはch 0・1・2を使い、ch 3だけが潰れた。PDはch 0・1だけを使う。学ぶ段の6シーンでも同じで、P6は6シーンともch 0〜2、PD6は6シーンともch 0・1を使っていた（表に列を足した）。
    - latentの確率モデルは共有の部品で、固定して送らない。潰れ方は学ぶ段で決まり、開発用のシーンにそのまま持ち込まれているように見える（Pはまだ1点）。
    - なので、PDとPの差には、辞書のほかに、1回の学ぶ段（seed 0）でlatentの潰れ方が分かれたことも入る。H45は決めた基準のまま判定し、latentの使い方は記述として並べる。
  - P vs O3（記述）：PSNRは+0.043 dB、サイズは+0.58%。特徴は+62.7 KB、latentは+12.0 KB、確率モデルは−37.1 KB、Gaussのスケールは−9.9 KB。
- 03:16、2本目（kitchen λ0.002、seed 0）を始めた（9.0 GB）。
- 06:04、2本目が終わった（学習2.72時間、最大のGPUメモリ4.51 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/30ja0run)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：31.125 dB / 3.069 MB。PD：31.130 dB / 3.058 MB。PDはPより、PSNRが+0.006 dB、サイズが−0.34%。
  - streamの差（PD − P）：latentは−37.3 KB（Pはch 0〜2、PDはch 0・1を使う）、Gaussのスケールは+7.2 KB、offsetは+7.0 KB、位置のスケールは+6.5 KB、特徴は+2.3 KB。
  - P vs O3：PSNRは−0.055 dB、サイズは+3.84%。特徴は+144.0 KB（PD vs O3は+146.3 KB）、latentは+23.0 KB、確率モデルは−37.1 KB。anchorはO3より5.1%少ない。
  - ここまでの2点では、PとPDはほぼ同じ点にある。O3との差の大きな部分（特徴のstreamの増え）は、辞書のありなしでほとんど変わらない。
- 06:04、3本目（bonsai λ0.002、seed 0）を始めた（9.6 GB）。
- 09:13、3本目が終わった（学習3.09時間、最大のGPUメモリ5.37 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tf24ac4n)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：32.243 dB / 2.602 MB。PD：32.255 dB / 2.572 MB。PDはPより、PSNRが+0.012 dB、サイズが−1.15%。
  - streamの差（PD − P）：特徴は−52.7 KB、latentは−19.0 KB、Gaussのスケールは+14.3 KB、offsetは+11.0 KB、anchorの座標は+10.8 KB。PDのanchorは、Pより4.5%多い。
  - P vs O3：PSNRは−0.106 dB、サイズは+3.71%。特徴は+141.6 KB、latentは+32.4 KB、確率モデルは−37.1 KB。anchorはO3より7.7%少ない。
  - λ0.002の3点の、anchorあたりの特徴のビット（O3 / PD / P）：counter 94.1 / 100.5 / 100.7、kitchen 68.9 / 78.9 / 79.9、bonsai 55.6 / 62.3 / 68.0。
    - PDのPに対する減りは、counter −0.2%、kitchen −1.3%、bonsai −8.4%。辞書の実質の項目（8.9、30.6、63.6）が多い点ほど、減りが大きい（3点、seed 0。記述）。
    - bonsaiでは、共有の確率モデルで増えた分（O3 → P：+12.4ビット）の約半分（46%）を、辞書が取り戻している（O3 → PD：+6.7ビット）。
- 09:14、4本目（counter λ0.008、seed 0）を始めた（7.8 GB）。
- 11:30、4本目が終わった（学習2.22時間、最大のGPUメモリ4.44 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kqvxutd1)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：28.143 dB / 1.073 MB。PD：28.268 dB / 1.071 MB。PDはPより、PSNRが+0.125 dB、サイズが−0.20%。
  - streamの差（PD − P）：latentは−19.8 KB、特徴は−16.0 KB、offsetは+14.1 KB、anchorの座標は+7.5 KB。PDのanchorは、Pより7.6%多い。
  - P vs O3：PSNRは+0.377 dB、サイズは−1.68%。この点でO3より0.5 dBほど高かったPD（E041）とOD（E033）に加えて、辞書なしのPも高い。O3のseed 0のこの点が低い、という読みと合う（O3のseed 1はE039）。
  - anchorあたりの特徴のビット（O3 / PD / P）：49.0 / 57.5 / 63.9。PDのPに対する減りは−10.0%。
    - λ0.002の3点（−0.2、−1.3、−8.4%）と合わせて4点。辞書の実質の項目（8.9、30.6、63.6、この点37.3）との並びは、きれいな単調ではない。
    - PDとPでanchorの数が違う（この点で7.6%）ので、anchorあたりのビットには、残るanchorの違いも入る。ただ、bonsai λ0.002とこの点では、PDはanchorが多いのに、特徴のstreamの合計も小さい。
- 11:31、5本目（kitchen λ0.008、seed 0）を始めた（9.0 GB）。
- 14:14、5本目が終わった（学習2.66時間、最大のGPUメモリ4.51 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sbffs9z9)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：28.807 dB / 0.960 MB。PD：29.217 dB / 0.954 MB。PDはPより、PSNRが+0.409 dB、サイズが−0.61%。
  - streamの差（PD − P）：特徴は−24.9 KB、latentは−18.5 KB、offsetは+14.5 KB、Gaussのスケールは+9.3 KB、anchorの座標は+7.3 KB。
  - anchor：PはO3より14.7%少ない（61,980 vs 72,624）。PDはPより7.5%多い。
  - P vs O3：PSNRは−0.563 dB、サイズは−1.87%。
- 14:14、6本目（bonsai λ0.008、seed 0）を始めた（9.6 GB）。
- 17:12、6本目が終わった（学習2.89時間、最大のGPUメモリ5.37 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jafzw6cp)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：30.117 dB / 0.919 MB。PD：30.165 dB / 0.941 MB。PDはPより、PSNRが+0.047 dB、サイズが+2.38%。
  - streamの差（PD − P）：latentは−24.8 KB、特徴は+18.8 KB、offsetは+12.4 KB、anchorの座標は+8.0 KB。
  - anchor：PはO3より13.5%少ない（63,917 vs 73,901）。PDはPより6.5%多い。
  - P vs O3：PSNRは−0.295 dB、サイズは−3.26%。
  - λ0.008の3点では、PのanchorがO3より10.9〜14.7%少なく、PD（4.1〜8.3%少ない）よりさらに少ない。PDはPより、PSNRが+0.05〜+0.41 dB高い。共有の確率モデルで特徴が高くつくほどanchorが刈られ、辞書はその分を一部戻している、という読みと合う（記述）。
- 17:12、7本目（counter λ0.0006、seed 0）を始めた（7.8 GB）。
- 18:08ごろ、マシンが止まり、7本目は37%（11,249回）で切れた（[研究ログ](../research_log/2026-11-25_outage_and_shared_prior_verdict.md)）。11-25 03:30に立ち上がった。
  - 03:36、キューを入れ直した。キューは、学ぶ段のDL3DVの6シーンの台帳と`decode_check`をもう一度通した（通った）。切れたrunのlogを`logs/failed_runs/E045/`に残し、7本目を初めからやり直す。
- 11-25 03:46、7本目（counter λ0.0006、seed 0）をやり直し始めた（7.8 GB）。
- 06:05、7本目が終わった（学習2.22時間、最大のGPUメモリ4.44 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bosvkf5q)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：29.819 dB / 5.633 MB。PD：29.847 dB / 5.671 MB。PDはPより、PSNRが+0.029 dB、サイズが+0.67%。
  - streamの差（PD − P）：特徴は+35.9 KB、offsetは+25.2 KB、latentは−30.5 KB。anchorは、ほぼ同じ（PDが0.5%多い）。
  - P vs O3：PSNRは−0.015 dB、サイズは+0.96%。特徴は+91.8 KB、確率モデルは−37.1 KB。
- 06:07、8本目（kitchen λ0.0006、seed 0）を始めた（9.0 GB）。
- 08:51、8本目が終わった（学習2.60時間、最大のGPUメモリ4.51 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/427qdcwx)）。台帳と`decode_check`が通った。同じ点の比べ（記述。seed 0の1点）：
  - P：31.761 dB / 6.140 MB。PD：31.787 dB / 6.149 MB。PDはPより、PSNRが+0.026 dB、サイズが+0.16%。
  - streamの差（PD − P）：latentは−37.9 KB、特徴は+37.1 KB、offsetは+10.7 KB。anchorはほぼ同じ（PDが0.2%少ない）。
  - P vs O3：PSNRは−0.027 dB、サイズは+2.59%。特徴は+159.9 KB、確率モデルは−37.1 KB。
  - λ0.0006の2点では、PDとPは、PSNRで0.03 dB以内、サイズで0.7%以内にある。
- 08:52、9本目（bonsai λ0.0006、seed 0の最後）を始めた（9.6 GB）。
- 11:50、9本目が終わった（学習2.93時間、最大のGPUメモリ5.36 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/79yxrewi)）。台帳と`decode_check`が通った。
  - P：32.975 dB / 5.060 MB。PD：32.940 dB / 5.071 MB。PDはPより、PSNRが−0.035 dB、サイズが+0.22%。
- seed 0の9本が揃った（記述。H45は、2 seedの平均曲線で、PDとPの18本ずつが揃ってから判定する）：
  - seed 0のBD-rate、PD vs P：PSNR −2.58%、SSIM −3.65%、LPIPS −3.24%。シーンごと（PSNR）は、counter −1.94%、kitchen −3.89%、bonsai −1.66%。3シーンとも、SSIM・LPIPSも負。
  - P vs O3：+5.41% / +7.01% / +7.69%（PD vs O3は+2.76% / +3.14% / +4.22%）。seed 0では、共有の確率モデルだけでO3より5.4%悪く、辞書がその約半分を取り戻している形になる。
  - 同じ点の差の大きいところは、λ0.008（kitchen +0.409 dB、counter +0.125 dB）。λ0.002とλ0.0006では、PDとPはほぼ同じ点にある。
  - 読むときの注意：
    - PDとPの差には、1回だけの学ぶ段でlatentの潰れ方が分かれたこと（Pはch 0〜2、PDはch 0・1）も入る。
    - seedだけの揺れは、O3のcounter λ0.002で0.07 dB・0.9%（E039）、PDのλ0.002の2点で0.05〜0.12 dB（E043）。
- 11:52、seed 1の1本目（counter λ0.002）を始めた（7.8 GB）。
- 14:10、seed 1の1本目が終わった（学習2.27時間、最大のGPUメモリ4.45 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fj6ei3qh)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
  - Pのseed 1：29.555 dB / 3.429 MB。seed 0より、PSNRが+0.101 dB、サイズが+9.61%。SSIM 0.9071（seed 0は0.9017）、LPIPS 0.2092（0.2186）。
  - anchorが、seed 0より17.8%多い（159,282 vs 135,192）。25,000回目のanchorの刈り込みで、生きているoffsetの割合が10.2%（seed 0は8.9%）になり、残るanchorが多かった。
    - 設定の違いはseedだけ（`config.yaml`の差は`seed`の1行）。2本の間のコードの変更は、解析と`gsclab.gpuroom`だけで、モデルは同じ。
    - 同じ点で、O3のseed 0と1のanchorの差は+0.7%、PDは+0.1%。Pのこの点だけ、seedで刈り込みが大きく変わった。
  - PDのseed 1（E043）との比べ：PDはPより、PSNRが−0.041 dB、サイズが−8.69%（anchorは14.3%少ない）。seed 0どうしでは+0.010 dB・+0.56%だった。
  - サイズとPSNRが一緒に動いたので、曲線の上では別の位置の点になる。BD-rateでの扱いは、18本ずつが揃ってからの判定に任せる（外れ値は除外しない）。
- 14:11、seed 1の2本目（kitchen λ0.002）を始めた（9.0 GB）。
- 16:31、seed 1の2本目が終わった（学習2.30時間、最大のGPUメモリ4.52 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hrm6tiyf)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
  - Pのseed 1：31.156 dB / 3.369 MB。seed 0より、PSNRが+0.032 dB、サイズが+9.79%。SSIM 0.9198（seed 0は0.9164）、LPIPS 0.1452（0.1509）。
  - anchorが、seed 0より17.0%多い（185,318 vs 158,443。刈り込みで生きているoffsetの割合は9.4%、seed 0は7.9%）。counter λ0.002（+17.8%）に続いて2点目。
    - 同じ2点で、PDのseed 1のanchorは、seed 0の+0.1%と−1.8%。O3は、counterで+0.7%。seedで刈り込みが大きく変わるのは、ここまでPだけである。
  - PDのseed 1との比べ：PDはPより、PSNRが−0.149 dB、サイズが−9.03%（anchorは14.8%少ない）。seed 0どうしでは+0.006 dB・−0.34%だった。
- 16:32、seed 1の3本目（bonsai λ0.002）を始めた（9.6 GB）。
- 19:12、seed 1の3本目が終わった（学習2.64時間、最大のGPUメモリ5.37 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8jv66ha2)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
  - Pのseed 1：32.441 dB / 2.864 MB。seed 0より、PSNRが+0.198 dB、サイズが+10.05%。SSIM 0.9389（seed 0は0.9352）、LPIPS 0.2010（0.2091）。
  - anchorが、seed 0より25.3%多い（180,872 vs 144,331。生きているoffsetの割合は5.25%、seed 0は4.31%）。O3のseed 0（156,366）より多い。
  - PDのseed 1との比べ：PDはPより、PSNRが−0.317 dB、サイズが−11.20%。
  - λ0.002の3点すべてで、Pのseed 1は、seed 0よりanchorが17〜25%多い（PDのseed 1は−2.4〜+0.1%）。
    - seedは、学習の視点の分け方を変えない（COSAの`Scene`は`shuffle=False`）。変えるのは、乱数で決まる初期値と、学習で視点を引く順だけである。
    - `set_seed`はモデルを作る直前に呼ばれるので、同じseedなら、シーンごとに学ぶ部品（送る944個）は、どのシーンでも同じ値から始まる。seedの効き目は、シーンをまたいで相関しうる。Pでは、seed 1の初期値が、3シーンとも刈り込みを弱める側に働いたように見える（原因は確かめていない）。
    - 2 seed × 3シーンは、seedについては2つの見本でしかない。H45は決めた規則のまま判定し、この点を読むときの注意として書く。
- 19:14、seed 1の4本目（counter λ0.008）を始めた（7.8 GB）。
- 21:28、seed 1の4本目が終わった（学習2.20時間、最大のGPUメモリ4.45 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8t52kpg8)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
  - Pのseed 1：28.631 dB / 1.311 MB。seed 0より、PSNRが+0.488 dB、サイズが+22.13%。SSIM 0.8769（seed 0は0.8570）、LPIPS 0.2606（0.2910）。
  - anchorが、seed 0より50.5%多い（90,859 vs 60,373。生きているoffsetの割合は4.83%、seed 0は3.27%）。O3のseed 0（67,723）より34%多い。
  - PDのseed 1との比べ：PDはPより、PSNRが−0.475 dB、サイズが−19.03%（anchorは31.4%少ない）。
  - Pのseed 1は、ここまでの4点すべてで、刈り込みが弱い（anchorはseed 0の+17.0〜+50.5%）。PDのseed 1は、同じ4点で−4.1〜+0.1%。
    - PとPDのシーンごとの部品は、同じseedなら同じ値から始まる（辞書のブロックは、それより後に作られる）。違うのは、固定した共有の部品（P6とPD6）である。Pの共有の部品とseed 1の初期値の組み合わせで、刈り込みが弱くなっているように見える（原因は確かめていない）。
- 21:29、seed 1の5本目（kitchen λ0.008）を始めた（9.0 GB）。
- 23:46、seed 1の5本目が終わった（学習2.24時間、最大のGPUメモリ4.52 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i52ltozg)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
  - Pのseed 1：29.743 dB / 1.228 MB。seed 0より、PSNRが+0.936 dB、サイズが+27.93%。SSIM 0.8912（seed 0は0.8649）、LPIPS 0.2000（0.2443）。
  - anchorが、seed 0より62.1%多い（100,453 vs 61,980。生きているoffsetの割合は3.99%、seed 0は2.35%）。O3のseed 0（72,624）より38%多い。
  - PDのseed 1との比べ：PDはPより、PSNRが−0.647 dB、サイズが−24.65%。
  - Pのseed 1のanchorの増えは、λ0.002の3点で+17〜25%、λ0.008の2点で+50〜62%。レートの重みが大きいほど大きい。
- 23:47、seed 1の6本目（bonsai λ0.008）を始めた（9.6 GB）。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.shared_prior_ablation` が自動生成。開発用の3シーン × 3レート）

共有の部品を学ぶ段（DL3DVの6シーン、各シーンを共有の部品を送らずに符号化。記述）：

| 学習 | シーン | λ | PSNR / SSIM / LPIPS | MB | latentの使うch |
|---|---|---|---|---|---|
| PD6（E041） | 074b6597 | 0.0006 | 37.636 / 0.9779 / 0.0803 | 2.035 | 0,1 |
| PD6（E041） | 43975fac | 0.002 | 32.036 / 0.8892 / 0.1819 | 1.463 | 0,1 |
| PD6（E041） | 6fbb0354 | 0.008 | 30.779 / 0.8879 / 0.1809 | 0.988 | 0,1 |
| PD6（E041） | 9689fea8 | 0.0006 | 31.470 / 0.9492 / 0.1646 | 2.142 | 0,1 |
| PD6（E041） | a9b62a77 | 0.002 | 30.632 / 0.9385 / 0.1124 | 3.043 | 0,1 |
| PD6（E041） | bc292846 | 0.008 | 31.478 / 0.9298 / 0.1867 | 0.727 | 0,1 |
| P6 | 074b6597 | 0.0006 | 37.628 / 0.9780 / 0.0804 | 2.039 | 0,1,2 |
| P6 | 43975fac | 0.002 | 31.923 / 0.8882 / 0.1830 | 1.469 | 0,1,2 |
| P6 | 6fbb0354 | 0.008 | 30.832 / 0.8885 / 0.1804 | 0.995 | 0,1,2 |
| P6 | 9689fea8 | 0.0006 | 31.581 / 0.9494 / 0.1646 | 2.134 | 0,1,2 |
| P6 | a9b62a77 | 0.002 | 30.670 / 0.9386 / 0.1120 | 3.051 | 0,1,2 |
| P6 | bc292846 | 0.008 | 31.583 / 0.9296 / 0.1873 | 0.732 | 0,1,2 |

同じ点の比べ（seed 0。PDはE041、PはこのE045）：

| シーン | λ | O3：PSNR / MB | PD | P | サイズ PD/P − 1 | ΔPSNR PD − P | streamの差 PD − P（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | latentの使うch（O3 / PD / P） |
|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 5.580 | 29.847 / 5.671 | 29.819 / 5.633 | +0.67% | +0.029 | +35.9 / +25.2 / +2.2 / +3.3 / -30.5 / +0.0 | 0,1,3 / 0,1 / 0,1,2 |
| counter | 0.002 | 29.412 / 3.110 | 29.465 / 3.146 | 29.455 / 3.128 | +0.56% | +0.010 | +13.1 / +6.1 / +11.7 / +0.4 / -15.7 / +0.0 | 0,3 / 0,1 / 0,1,2 |
| counter | 0.008 | 27.766 / 1.092 | 28.268 / 1.071 | 28.143 / 1.073 | -0.20% | +0.125 | -16.0 / +14.1 / +5.7 / +4.9 / -19.8 / +0.0 | 0,1,2,3 / 0,1 / 0,1,2 |
| kitchen | 0.0006 | 31.788 / 5.985 | 31.787 / 6.149 | 31.761 / 6.140 | +0.16% | +0.026 | +37.1 / +10.7 / -0.1 / +0.8 / -37.9 / +0.0 | 0,2,3 / 0,1 / 0,1,2 |
| kitchen | 0.002 | 31.180 / 2.955 | 31.130 / 3.058 | 31.125 / 3.069 | -0.34% | +0.006 | +2.3 / +7.0 / +7.2 / +6.5 / -37.3 / +0.0 | 0,3 / 0,1 / 0,1,2 |
| kitchen | 0.008 | 29.370 / 0.978 | 29.217 / 0.954 | 28.807 / 0.960 | -0.61% | +0.409 | -24.9 / +14.5 / +9.3 / +5.1 / -18.5 / +0.0 | 0 / 0,1 / 0,1,2 |
| bonsai | 0.0006 | 33.015 / 4.875 | 32.940 / 5.071 | 32.975 / 5.060 | +0.22% | -0.035 | -1.0 / +10.1 / +10.6 / +1.1 / -14.6 / +0.0 | 0,3 / 0,1 / 0,1,2 |
| bonsai | 0.002 | 32.349 / 2.509 | 32.255 / 2.572 | 32.243 / 2.602 | -1.15% | +0.012 | -52.7 / +11.0 / +14.3 / +4.6 / -19.0 / +0.0 | 0,3 / 0,1 / 0,1,2 |
| bonsai | 0.008 | 30.413 / 0.950 | 30.165 / 0.941 | 30.117 / 0.919 | +2.38% | +0.047 | +18.8 / +12.4 / +2.9 / +3.8 / -24.8 / +0.0 | 0,1,2,3 / 0,1 / 0,1,2 |

BD-rate（runの数：PD seed 0：9/9、PD seed 1：7/9、P seed 0：9/9、P seed 1：5/9、O3 seed 0：9/9、O3 seed 1：1/9）：

| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |
|---|---|---|---|---|
| H45：PD vs P（PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0） | -2.58% / -3.65% / -3.24% | — | — | 揃ってから |
| 記述：P vs O3 | +5.41% / +7.01% / +7.69% | — | — |  |

<!-- results:end -->
