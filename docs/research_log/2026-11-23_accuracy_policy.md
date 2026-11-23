# 2026-11-23 実験の方針：時間より正確さ

## ユーザーの指示（04:30ごろ）

- DCAEのように外部の特徴（符号器と復号器が持つ辞書）を持つ軸は、維持する。
- 時間を理由に、簡単な実験や検証にしない。deep learningでは、理論上うまく行かなそうでも、学習してみたら行くことが多い。一つ一つの仮説を、時間をかけて、適切で正確な実験で確かめる。

## 外部の辞書の軸（確認）

- 軸の本体は[E041](../experiments/E041_shared_prior.md)：DL3DVで学んだ辞書と確率モデルを固定し、送らずに使う（DCAEの形）。
- [E033](../experiments/E033_dict_context.md)・[E037](../experiments/E037_feature_slices.md)は、シーンごとに学んで送る辞書（比べる相手）。
- [E035](../experiments/E035_shared_render.md)・[E042](../experiments/E042_shared_render_film.md)・[E038](../experiments/E038_shared_render_codec.md)は、特徴の典型構造の外部辞書（段階C）の土台：特徴の空間をシーンをまたいで揃える。
- E035のanchorの減り（−16%）は副産物として記録する。軸は外部の辞書のまま。

## 時間を理由にしていた判断（振り返り）

- E035の関門G35a：Scaffold-GSの段のPSNRだけで、最終の指標の実験（E038）を止めた。
- E042：共有の学習をやり直さず、FiLMを開発用のシーンでだけ学ぶ形にした。
- E041：共有の部品を学ぶシーンを6つにした（学習を約10時間に収めるため）。
- どの判定もseed 0の1本。効果（1%前後）とseedの差が同じくらい。
- GPUの順番で、seedの物差し（E039）を最後にした。

## 改めたこと（04:38）

- 方針を[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §6に書いた。判定は最終の指標だけ、関門で次の実験を止めない、3 seedで読む、共有の部品の学習の形とデータの量を実験として確かめる、順番は論理で決める、判定基準は変えない。
- [E038](../experiments/E038_shared_render_codec.md)を回す（S128、H38は事前登録のまま。G35aの不成立は記録に残す）。tmux `e038`。
- [E042](../experiments/E042_shared_render_film.md)の段階Bは、G42aに関係なく回す（G42aの判定の前に決めた）。
- [E039](../experiments/E039_o3_seed_reference.md)にseed 2を足した（runはまだない）。キューを入れ直した。
- [E043](../experiments/E043_three_seeds.md)を事前登録：O0・OD・OS・OSD・PD・SB・SBFにseed 1・2を足し、各仮説の同じ基準を3 seedの平均曲線に当てる。どの形を育てるかは、3 seedの判定で決める。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E033 → E041 → E042 → E038 → E037 → E039。始めた実験を終え、軸の本体（E041）を先に。
- これから設計する実験（それぞれ事前登録してから）：
  - FiLMを共有の学習の中でも学ぶ形（`scaffold_shared_pretrain`の`pretrain.film`は用意した）。
  - 外部の辞書・確率モデルを学ぶシーンを増やす実験（データの量で効き方がどう変わるか）。各シーンを全λで学ぶ形も含める。
- 見込み：いまのseed 0の実験とE043、上の2つで、GPUの時間で2週間ほど。
