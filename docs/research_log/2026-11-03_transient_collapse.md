# 2026-11-03（深夜）：E003 `seed1` — 公式int設定の一時崩壊

## 要点

- **E003 `seed1`（公式int設定・seed 1）は最終的に崩壊しなかった**（latent 6.77% ≥ 0.5%）。事前規則どおり「崩壊は公式設定で毎回起きるわけではない（偶発的にも起きる）」と記録した。
- ただし途中では崩壊していた（latent coding scale 5Kで1.6e-4、float・`qat5k`は0.54〜0.56）。scaleは崩壊状態のままゆっくり上がり、16Kで回復した。最終checkpointのobserver値域は健全なrunと同じ形（幾何文脈 160〜250段）。遅い回復の分、`qat5k`より5.2%大きい（PSNRは同等、29視点の対応差 −0.001 ± 0.064 dB）。
- **公式int設定のrunは5本すべて2.5〜5K時点で崩壊状態だった**：playroom seed 0（回復せず、最終崩壊）、playroom seed 1（16Kで回復）、drjohnson λ=0.004（17Kで回復）、bicycle λ=0.002（学習中、12Kで回復）、観測run（3Kまで）。崩壊は抜け出しにくい状態であって吸収状態ではなく、observerが凍結される25Kまでに回復できなかったrunが最終崩壊になる。
- **訂正**：[2026-11-02](2026-11-02_latent_collapse.md)の「scaleを戻す利得が勾配に現れず固定される」は強すぎた。scaleを押し上げている勾配の出どころは特定していない。E003のH1判定（`qat5k`での事前基準）は変わらない。
- E004 Stage 1を開始した（00:01）。F2 seed 0の最初の1.1K iterは設計どおり（latent scale 0.11〜0.13で崩壊の谷がなく、幾何文脈は168〜235段）。判定は4 runが揃ってから。

## やったこと

1. E003 `seed1`の集計。最終checkpointのobserver値域（25Kで凍結）をseed 0・seed 1・`qat5k`で比較し、E003に追記した。
2. 記述用の定義「一時崩壊」（最終崩壊ではないが5K時点のlatent coding scale < 0.01）と「回復iter」（5Kより後でscale ≥ 0.05になった最初の記録iter）を`gsclab.analysis.baselines.collapse_state`に実装した（テスト付き）。E001・E003・E004の表に併記する。
3. E004：前提の追記と、Stage 2で一時崩壊・回復iterも記録する旨を、Stage 1・2の結果を見る前に追記した（判定基準は変更なし）。

## 判断と注意

- 一時崩壊の定義は`seed1`を見た後に置いたもので、記述にだけ使い、どの判定にも使わない。
- E001の公式int版ベースラインは、最終崩壊していない点でも一時崩壊の影響を受けている可能性がある（playroomでは16Kで回復しても`qat5k`比 +5.2%）。大きさはE004 Stage 2（対策 vs 公式int版のBD-rate）で測る。
- playroomの3 runでは回復が遅いほど悪いが、3 runだけの観察で一般化しない。

## 実行中

- tmux `baselines`：E001 bicycle λ=0.002（00:40頃終了の見込み）→ garden → room → Phase B。
- tmux `e004`：Stage 1（F2 seed 0 → F2 seed 1 → F1 seed 1）。
- tmux `pilot0-watch`：bicycle・garden・roomのE001が終わり次第Pilot 0。

## 次にやること

- bicycleのPilot 0でG1表を更新し、gardenが揃ったらG1を判定する（事前規則）。
- E004 Stage 1の判定と、選択規則に従ったStage 2の投入。
