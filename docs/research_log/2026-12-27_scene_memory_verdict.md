# 2026-12-27：復号済みの行を探す窓を、部分からシーンの全体に広げると、取っておくシーンの主な記号がさらに約1.1%減る（E085の判定）

- 書いた時刻：2026-12-27 15:00（UTC）
- 前の記録：[2026-12-27_part_token_verdict.md](2026-12-27_part_token_verdict.md)、途中の記録は[2026-12-23_scene_memory_heldout.md](2026-12-23_scene_memory_heldout.md)と[2026-12-24_scene_memory_coded.md](2026-12-24_scene_memory_coded.md)
- 判定の全体：[E085のノート](../experiments/E085_fcgs_scene_memory.md)の「結論」と「第2段」の集計。

## 問い

- FCGSは、シーンを100万個ずつの部分に分けて、別々に符号化する。[E084](../experiments/E084_fcgs_memory_form.md)のMは、同じ部分の中で先に復号した行だけを、記憶（復号器が復号しながら作る辞書）として読む。
- 前の部分の復号済みの行も候補にすると、もっと減るか。頭を学び直さなくても減るか。

## 判定（heldout100eの100シーンの全部分、λ4e-4、seed 0と1、FCGSの算術符号器が書くビット）

| 比べ | シーンごとの平均 ± SE | seedごとの平均 | 判定 |
|---|---|---|---|
| S（シーンの記憶で学んだ頭） vs M（H85-S） | **+1.063 ± 0.113%**（98/100） | +1.059 / +1.066 | 成り立つ |
| MS（Mの頭のまま、候補だけ広げる） vs M（H85-E） | **+0.874 ± 0.097%**（60/100、残りの40はちょうど0） | +0.872 / +0.876 | 成り立つ |
| S vs MS（学び直しの分。記述） | +0.192 ± 0.019%（98/100） | +0.190 / +0.194 | — |

- run：S [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wgk6drla)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/csyehi4j)、MとMS [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6fulah0a)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/12wsts98)。最後のrunは12-27 14:50に終わった。

## 分かったこと

1. 得は、部分が2つ以上のシーン（60）だけに出る。そこでは+1.75〜1.76%、後ろの部分だけで見ると+5.4〜5.5%。部分が1つのシーンでは+0.02%で、ほぼ0。
2. 窓が広いほど得は増える。最後でない部分で、前の部分が1つなら+2.5%、4つ以上なら+6.0%（MS vs M、理想のビット。2つのseedで同じ形）。
3. 得の約8割は、頭を学び直さずに出る。「どこまで読むか」が効いていて、「読み方の学び直し」の分は小さい。

## 次

- いまの系（[E092](../experiments/E092_fcgs_combined_head.md)・[E093](../experiments/E093_fcgs_learning_head.md)）の記憶Rは、これをさらに広げた形（それまでに復号した全部の行）である。この判定は、devで先に選んだその形を、取っておくシーンの実バイトで支える。
- 新しい頭の上でも、前の部分が要るかは、E092のH92-R（RとRpの比べ）が判定する。
