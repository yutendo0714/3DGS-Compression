# E003：COSA-GS int版（QAT）でのanchor latent崩壊

- 作成：2026-11-02（仮説・判定基準は結果を見る前に固定） / 状態：実行中（tmux `e003`）
- W&B：group `E003`

## 発端（E001の観察）

deep_blending/playroom、λ=0.004、同じScaffold初期値（E000）：

| | latent stream | 特徴 stream | 合計 | PSNR | `anchor_latent_coding_scale`（5K / 30K） |
|---|---|---|---|---|---|
| int（公式QAT設定） | 144 B（全シンボル0） | 740,819 B | 1,567,792 B | 30.907 dB | ≈0 / 0.020 |
| float | 137,390 B | 390,054 B | 1,351,557 B | 30.902 dB | 0.54 / 1.15 |

両者とも学習開始後500 iterでlatentの量子化スケールが4.0→約0.005へ落ちるが、floatは回復し、intは回復しない。int版は同PSNRで16%大きい。論文の表ではplayroom λ=0.004のQAT/float比は1.005なので、著者のQAT学習では崩壊していない（一方で論文の低レート点にはQATがfloatより10〜30%大きく画質も上がらない点が複数ある：truck/train/playroom/drjohnson λ=0.016 など）。

## 仮説

- **H1（メカニズム）**：学習初期にlatentの量子化スケールが極小になると、学習時の`latent + noise/scale`が巨大になり、QATの活性fake-quant（per-tensor int8、`anchor_latent_context`と`anchor_latent_entropy`の入力）がその値域に合わせられて、意味のあるlatent値を0へ丸める。latentが歪みに寄与しなくなるのでスケールを戻す勾配が生じず、崩壊が固定される。floatには活性量子化がないので回復できる。
- **H0**：崩壊は乱数による偶発で、QATとは無関係。

## 実験（playroom λ=0.004、E000のScaffoldを共有）

| run | 変更点 | 目的 |
|---|---|---|
| `int_lmb0.004_seed1` | 公式int設定、`train.seed=1` | 公式設定で崩壊が再現するか（偶発性） |
| `int_lmb0.004_qat5k` | `model.qat_start_iteration=5000`（fake-quantの開始をfloatが回復した後へ遅らせる。observerは0から観測） | H1の検証 |

## 判定基準（事前固定）

- 「崩壊」＝ latent 4本のpayload合計が全体の0.5%未満。
- `qat5k`が崩壊せず、かつ同PSNR換算でfloat run（E001 `float_lmb0.004`）比 +5%以内 → H1を支持。
- `qat5k`も崩壊 → H1を棄却（別の原因を探す）。
- `seed1`が崩壊すれば「公式設定で崩壊が再現する」、しなければ「偶発的にも起きる」と記録する。
- `qat5k`の bitstream は通常のint復号器で復号し、評価は公式の`evaluate`（復号後モデルで描画）による。

## 結果

（未実施）
