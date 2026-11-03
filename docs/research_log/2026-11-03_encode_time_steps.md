# 2026-11-03（深夜2）：bicycleのPilot 0と、符号化時ステップ調整（E005）

## 要点

- **E002：bicycle（G1必須シーン）でも3案の上限はすべて5%未満**（Orbit 1.23%、ReCo-A −0.30%、Set 1.96%）。G1必須3シーン中2つ（playroom・bicycle）と追加のdrjohnsonで全案が基準未満。G1の最終判定はgardenを待つ（事前規則）。
- **E001 bicycle λ=0.002**：24.733 dB / 3.959 MiB。論文QAT点に対し −0.37 dB / −38%だが、論文曲線の同サイズの点と比べるとfloat曲線に −0.03 dB、QAT曲線に −0.10 dB。同じλでも低レート側の点に落ちている。latentは一時崩壊して12Kで回復。
- **E005（事前登録、実bitstream・PSNR/SSIM/LPIPS）：学習後に符号化側だけで量子化ステップを変えても一般的な改善にはならない**（H5不成立 2/4 run）。E002追加分析5で見えた「ステップを細かくするとλ曲線より安くPSNRが上がる」はplayroomだけの効果で、playroomでもLPIPSではλ曲線より悪い。drjohnson・bicycleでは細かくしても得にならない。
- 事前に書いた不成立時の理由の想定（model bits・indexの付け替えによる過大評価）は外れた。実bitstreamはmodel bitsの推定とほぼ一致し（playroom β=0.9で +3.08% vs +2.82%）、不成立の理由はシーン依存性。E005のノートにそのまま記録した。

## やったこと

1. bicycleのPilot 0（tmux `pilot0-watch`が自動実行）。G1表を再生成し、E002にbicycleの節を追加。
2. E005を事前登録し（実行前にコミット）、`gsclab.probes.encode_steps`（`log_<属性>_coding_scale`をずらして公式の`compress()`→公式の`decompress()`→公式の`evaluate_views`）と`gsclab.analysis.encode_steps`（同指標換算サイズ比と事前規則）を実装。β=1の再符号化は4 runとも元の`scene.bin`とバイト一致。
3. `float_slope`をSSIM・LPIPSにも使えるようにした（テスト追加、15件パス）。

## 判断と注意

- E005のβ=1.12（粗くする方向）でbicycleが3指標とも r ≈ 0.98〜0.99 だが、PSNRの対応差の標準誤差は傾き換算で2〜3%に当たり、誤差の範囲として扱う。
- 学習で決まるステップはλ曲線とほぼ同じ効率。健全なモデルでの「残りの余地」の監査（E002追加分析1〜6、E005）は、文脈・ステップ・anchor集合のどれも数%未満という結果で揃った。

## 実行中

- tmux `baselines`：E001 garden λ=0.002（その後 room → Phase B）。
- tmux `e004`：Stage 1（F2 seed 0 → F2 seed 1 → F1 seed 1）。
- tmux `pilot0-watch`：garden・roomのE001が終わり次第Pilot 0。

## 次にやること

- gardenのPilot 0でG1を判定する（事前規則、Orbitのステップ上限の再現性の注記付き）。
- E004 Stage 1の判定と、選択規則に従ったStage 2の投入（`scripts/train/queue_E004_stage2.sh F1|F2`）。
