# 2026-12-24（夜）：E085のMのseed 0がheldout100eで揃い、シーンの記憶（S）は、実バイトでもMより1.06%少なかった（学び直さないMSは0.87%少ない。seed 0）。E077のλ16e-4では、TokenでFMより0.82%少なく、FDpTのメモリ不足は値を変えずに直した

- 書いた時刻：2026-12-24 19:37
- 前の記録：[2026-12-23_scene_memory_heldout.md](2026-12-23_scene_memory_heldout.md)
- どの数字も、判定に使わない記述である。判定は、それぞれのノートの規則どおり、取っておくシーンで、2つのseedで行う。

## E085：Mのseed 0のheldout100eの評価（[ノート](../experiments/E085_fcgs_scene_memory.md)の12-24 19:33の項）

- [6fulah0a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6fulah0a)（26.5時間）：同じ行で、2つのarmを符号化した。
  - M：E084の記憶。
  - MS：Mの頭のまま、シーンの前の部分の行も候補にする。
- 判定と同じ量（主な記号の実バイト）で比べた。seed 0だけで、値はシーンごとの節約率の平均 ± SE（正のシーンの数）である：

  | 比べ | 全シーン（100） | 部分が2つ以上（60） | 部分が1つ（40） | devのseed 0（理想のビット、20シーン） |
  |---|---|---|---|---|
  | S vs M（H85-S） | +1.059 ± 0.113%（95/100）、合計+1.880% | +1.751%（60/60） | +0.022%（35/40） | +1.418 ± 0.262%（19/20） |
  | MS vs M（H85-E） | +0.872 ± 0.097%（60/100）、合計+1.585% | +1.454%（60/60） | 0 | +1.201 ± 0.229%（14/20） |
  | S vs MS（学び直しの分） | +0.190 ± 0.019%（95/100）、合計+0.300% | +0.303%（60/60） | +0.022%（35/40） | +0.221 ± 0.041%（19/20） |

- 節約は、部分が2つ以上のシーンだけから来る。部分が1つのシーンでは、MSはMと同じで、SとMの差も0.02%だった。
  - 全シーンでの値は、devより小さかった。理由は2つある：
    - 部分が2つ以上のシーンの割合が、devより低い（heldout100eは60%、devは70%）。
    - そのシーンでの節約も、devより小さい（理想のビットで+1.785%、devは+2.016%）。
- 学び直さないMSが、Sの節約の約82%を得た（devでは約85%）。
- 算術符号のビット／理想のビットは、3つのarmでほぼ同じ（1.0164〜1.0168）だった。そのため、実バイトでの節約は、理想のビットでの節約より約0.02ポイント小さいだけだった。
- seed 0だけで見ると、S vs MとMS vs Mのどちらも、基準1・2・4の形を満たす。判定は、Mのseed 1の評価の後に、2つのseedの平均とseedごとの平均で読む。
- 次の順番：
  1. Mのseed 1のdevの評価（[19ovvctx](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/19ovvctx)、19:30から。devのseed 0は3.3時間）
  2. Mのseed 1のheldout100eの評価（約26時間）
  3. 集計（判定）。12-26の未明から朝ごろの見込みである。

## E077：λ16e-4のseed 0（heldout100b。[ノート](../experiments/E077_fcgs_part_token.md)）

- FM（[sbv4jw1a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sbv4jw1a)、12-23 18:38まで）とFMpT（[mkgv1nf2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mkgv1nf2)、06:03まで）が揃った。
  - FMpT vs FM（H77-Tの量。主な記号＋Tokenの理想のビット）は、+0.821 ± 0.018%（100/100）だった。
    - 他のλでも、ほぼ同じだった：λ4e-4のseed 0が+0.813%、seed 1が+0.760%、λ1e-4のseed 1が+0.768%。
  - FMの算術符号のビット／理想のビットは1.0212だった。λ4e-4（1.0137）やλ1e-4（1.0098）より大きく、上乗せの94%はfea（1.0944）である。
- FDpT（[7apijj2w](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7apijj2w)、06:06から）は、11:32に、3.5 GBの枠を超えて止まった。
  - 止まった所：各部分の下ごしらえの量子化。
  - 原因：λ16e-4ではfeaの行が多い（1つの部分で約98万行）。FCGSの量子化は、行の数 × 256の配列を3つ同時に持つので、約2.8 GiBになった。
  - 直し：量子化を行の塊ごとに行うようにした（3223451）。
    - 値は一字一句同じである。FCGSの量子化と比べるCPUの試験と、λ16e-4のネットワークでのGPUの確かめで一致した。
    - その部分でのピークは、約2.95 GiBから約1.19 GiBに下がる見込みである。
  - 古いコードのままの2回目の試行は、止めた。FDpTは、新しいキューe077dが同じ設定で回し直す（GPUの順番はe077cのすぐ後ろ）。
- FDrpT（[nef05rm5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nef05rm5)、12:02から、直したコード）は、19:35の時点で7.5時間、メモリの問題なく回っている。
  - FDpTが止まった5.4時間目は過ぎた。ただ、部分ごとの進みはどこにも出ないので、問題の部分を通ったかは、終わったときに確かめる。
- 24本のうち17本が終わった。残りの7本：
  - λ16e-4のseed 0：FDrpT（回っている）と、e077dのFDpT
  - λ16e-4のseed 1：4本
  - e077cのFM（λ1e-4・seed 0）

## E084：MCのseed 1（[ノート](../experiments/E084_fcgs_memory_form.md)）

- [6y9m3i8s](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6y9m3i8s)：19:35の時点で37,700 / 40,000回。学びは22:40ごろに終わり、同じrunでdevの評価が続く。
- そのあと、RとLのseed 1が続く。揃ったら、第1段を2つのseedで読む。

## E074：seed 1の学び（[ノート](../experiments/E074_fcgs_geo_context.md)）

- lane c：VM（λ1e-4・seed 1、[0c6s1ojc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0c6s1ojc)）は44,700 / 80,000回。12-26の0時半ごろに終わる見込みである。
- lane d：VD（λ1.6e-3・seed 1、[d8jyq4nb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d8jyq4nb)）は36,400 / 80,000回。12-26の昼過ぎに終わる見込みである。

## テーマとしての読み（下からと上から）

- 下から：
  - 判定と同じ量（実バイト）でも、前の部分を候補にする効き目が、取っておくシーンで出た（seed 0）。節約は、部分が2つ以上のシーンだけから来る。
  - その大部分（約82%）は、頭を学び直さなくても得られた（MS）。
    - 効いているのは主に、候補の集合を前の部分に広げることである。
    - 頭を学び直す分（S vs MS）は+0.19%と小さい。
  - 算術符号の上乗せは3つのarmでほぼ同じなので、理想のビットの差は、ほぼそのまま実バイトの差になった。
- 上から：
  - 動画の符号化では、参照ピクチャを増やしても、予測の仕組み（動き補償）は同じで、選べる元が増えるだけである。
    - MSはこれに当たる。Sは、さらに頭を、前の部分の候補に合わせて学んだ形である。
  - LZ77で窓を広げたときの効き目も、写す元が増えることから来る。その大きさは、窓の中に似たものがどれだけあるか（ここでは、前の部分に近い行がどれだけあるか）で決まる。
- 合わせると、前回の読み（効く辞書は、復号器がシーンを復号しながら作り、3次元の位置で引く辞書）は、実バイトでも崩れていない（seed 0）。
  - 次の実験も、この読みを確かめる。E087は窓（段の中の先の区切りと前の部分）を、E088は写すことと同じ大きさのパラメトリックな文脈を比べる。

## GPUの見通し

- いまの5つのjob（20.5 GB）：
  - E074のlane c：VM（λ1e-4・seed 1）
  - E074のlane d：VD（λ1.6e-3・seed 1）
  - E077：FDrpT（λ16e-4・seed 0、12:02から）
  - E084：MC（seed 1。学びは22:40ごろまでで、続いてdevの評価）
  - E085：Mのseed 1のdevの評価（19:30から）
- e077c（FM、λ1e-4・seed 0）とe077d（FDpT、λ16e-4・seed 0）は、それぞれ3.5 GBで空きを待っている。
  - GPUの順番で前にあるキュー（E084、E077b、E085）は、次のjobを続ける。そのため、2つが始まるのは、前のキューが終わって枠が空くときである。
    - e077cは、E085のキューが終わるとき（12-26の未明から朝ごろ）の見込みである。
    - e077dは、その次に枠が空くとき（E077bのキューが、λ16e-4のseed 1の4本を終えるころ）の見込みである。
- 手のprobe（codecp・e086p・e083p）と、E086〜E090も、空きを待っている。

## 次

- 見張りの知らせごとに記録する：
  - E085：Mのseed 1のdevとheldout100eの評価 → 第2段の判定。
  - E077：FDrpT（λ16e-4・seed 0。問題の部分を通ったかを確かめる）→ λ16e-4のseed 1の4本、e077c、e077d → 24本での判定。
  - E084：MCのseed 1のdevの評価 → RとLのseed 1 → 第1段の読み。
  - E074：seed 1の学び → heldoutの評価 → 判定。
- 待っている問い：回転の正規化の件と、feaの死んだチャネルの符号化の直し（テーマ外。ユーザーの返事を待つ。実験はしない）。
