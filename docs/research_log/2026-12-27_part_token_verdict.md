# 2026-12-27：部分ごとの小さな副情報（Token）は、FCGSの記号を約0.8%減らす。しかし、それと組んでも、学んだ辞書は同じ大きさのMLPに勝てなかった（E077の判定）

- 書いた時刻：2026-12-27 13:36（UTC）
- 前の記録：[2026-12-26_local_regression.md](2026-12-26_local_regression.md)
- 判定の全体：[E077のノート](../experiments/E077_fcgs_part_token.md)の「結論」と「第2段の集計」。

## 問い

- FCGSの確率モデルに足した4つ目の成分（FM）は、どのシーンにも同じ形で当てはめる。シーン（の部分）ごとに小さな符号（Token）を送って、その成分を合わせたら、送る分を引いても減るか。
- Tokenがあれば、「どの項目を引くか」をシーンごとに変えられる。それなら、外の辞書の形は、同じ大きさの普通のネットワーク（MLP）に勝つか。

## 判定（heldout100bの100シーンの全部分、λ 3つ × seed 2つ、24本。Tokenのビットを足した主な記号）

| 比べ | 平均 ± SE | λ 1e-4 / 4e-4 / 16e-4 | 判定 |
|---|---|---|---|
| TokenつきのMLP vs FM（H77-T） | **+0.813 ± 0.018%** | +0.790 / +0.786 / +0.861 | 成り立つ |
| Tokenつきの学んだ辞書 vs TokenつきのMLP（H77-D） | **−0.113 ± 0.005%** | −0.108 / −0.110 / −0.122 | 成り立たない |
| Tokenつきの学んだ辞書 vs 乱数で固定した辞書（H77-D） | +0.019 ± 0.002% | +0.042 / +0.012 / +0.004 | 基準4（0.5%）に届かない |

- 最後の8本（λ16e-4）：[FM s0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sbv4jw1a)・[s1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rzjp15uw)、[FMpT s0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mkgv1nf2)・[s1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cyh0n84m)、[FDpT s0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pw8tpe5p)・[s1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/psdd3143)、[FDrpT s0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nef05rm5)・[s1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/irzno3fm)。ほかの16本のリンクは、ノートの経過にある。

## 分かったこと

1. **外の辞書が「何を覚えているか」は、ここでもビットに効かなかった。** E069（Tokenなし）、E074のdev（geoの文脈つき）に続いて、3つ目の設定で同じ答えになった。乱数で固定した表と、学んだ表が、ほとんど同じ働きをする。
2. **効くのは、シーンに固有の情報である。** ただし、送って伝えるやり方では0.8%にとどまる。復号済みの行を読むやり方（[E084](../experiments/E084_fcgs_memory_form.md)以降）は、何も送らずに、devで4%から20%前後まで減らしている。
3. だから、「共有の辞書」にあたるものは、シーン自身の復号済みの行の側に置く、といういまの系の立て方は変えない。共有の知識が残っている場所は、FMと「記憶の読み方」（頭の重み）である。後者が要るかどうかは、[E093](../experiments/E093_fcgs_learning_head.md)が答える。

## 事前の「次」から外したこと

- E077のノートは、「H77-Tだけが成り立つとき、次は、E074の文脈とTokenを合わせた形を登録する」と決めていた。いまは登録しない。
- いまの系は、復号済みの位置のようすを頭が直接読み、シーンに合わせる役目は、復号しながらの学び（E093）が受け持っている。E091の下見では、この頭に対して、符号器が直しを送る形も、少数の係数で頭を変調する形も、割に合わなかった。
- E074とE093の判定のあとで、「固定の頭＋Token」を候補に戻すかどうかを決める。
