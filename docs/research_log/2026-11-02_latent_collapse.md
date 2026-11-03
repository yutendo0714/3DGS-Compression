# 2026-11-02（夜）：Pilot 0の2シーン目と、int版（QAT）のanchor latent崩壊

## 要点

- **公式int版（QAT）はanchor latentを崩壊させることがある**。playroom λ=0.004では公式設定で2回とも崩壊（E001、E003観測run）。崩壊したint版は同PSNRでfloat版より16%大きい。
- **機構を特定した**（E003 H1′）：活性量子化はper-tensorで、latent entropy段・融合層の入力は「幾何文脈（値域 約0〜30）」と「学習時latent `latent + noise/scale`」の連結。scaleが下がると後者の値域が ∝ 1/scale で爆発し（500 iterで幾何文脈の40倍、2.5Kで±2.8×10⁵）、1K iter以降は幾何文脈全体が入力int8ステップの1段未満になる。すべての属性の確率モデルから幾何文脈が消える。observerの値域は微分不可能なので、scaleを戻す利得が勾配に現れず固定される（**2026-11-03訂正**：固定ではなく、ゆっくり回復することがある。[2026-11-03](2026-11-03_transient_collapse.md)）。
- **QAT開始を5Kへ遅らせるだけで崩壊は起きず、int版はfloat版と同等のRD**（E003 `qat5k`、H1を事前基準で支持）。公式int版比で −12.6%（PSNR +0.083 ± 0.040 dB）。COSA-GSの主張点であるビット一致（int8 QAT）のRDコストは、崩壊を避ければこの点ではほぼ0。
- **Pilot 0（E002）**：drjohnson（追加シーン）でも3案の上限はすべて5%未満（Orbit 2.45%、ReCo-A 0.09%、Set 3.60%）。latentが生きているシーンでは文脈系の上限（残差TC、k-means oracle、空間文脈）がplayroomより大幅に小さく、playroomの上限は崩壊モデル上の過大評価側だった。G1の判定はbicycle・garden待ち（事前規則）。

## やったこと

1. E002：drjohnsonのPilot 0、G1集計表を自動生成する`gsclab.analysis.pilot0_summary`。
2. E003：崩壊したcheckpointのobserver値域を読み、H1をH1′へ具体化（qat5k・seed1の結果を見る前にノートへ記録）。値域を記録する観測run（3K iter）で予測どおりの軌跡を確認。`qat5k`完了でH1を判定。
3. 実装：
   - `gsclab.models.cosa_int`（`xint`）：公式int版のサブクラス。既定値では公式と同一（設定を項目ごとにテスト）。`observer_log_every`（値域の記録）と`latent_context_rounding`（文脈へ復号器と同じ丸めlatentを渡すstraight-through、単体テストで順方向の値・レート項・勾配を確認）。
   - ledgerは学習に使ったモデルクラスで再構築（launch.jsonのmodule）。`gsclab.replay --resummarize`で要約だけやり直せる（観測runのledger失敗を修復）。
   - `gsclab.analysis.latent_collapse`：E003の表（崩壊の定義・同PSNR換算は事前定義どおり）。
4. E004を事前登録：F2（丸めlatent文脈、公式スケジュール）とF1（QAT 5K開始）を2 seedずつ比べ、固定規則で選んだ対策でdeep_blending 2シーンの5点曲線を作り、公式int版とBD-rateで比較する。

## 判断と注意

- 単一点の同PSNR換算は危うい：playroomの論文float曲線の傾きは1.79/dBで、0.05 dBの差が約9%に相当する。視点間の対応差（29視点の平均±標準誤差）を必ず併記し、主張はBD-rate（5点）で行う。`qat5k`のfloat比0.866（換算値）は主張しない。
- E001の公式int版ベースラインは、崩壊した点で過小評価になる。ベースライン表には各点の崩壊の有無（latent < 0.5%）を記録する。論文のQAT表でもλ=0.016などでQATがfloatより10〜30%大きい点があり、同じ現象の可能性がある（確認はできない）。
- GPU：独立な実験を並行させるため、学習ストリームを2本（ベースラインのキュー＋実験のキュー）まで同時に走らせる方針に変更した（立ち上げ時は逐次実行）。計時は比較に使わない（Phase 3で単独実行して再計測）。

## 実行中

- tmux `baselines`：E001 bicycle λ=0.002（約99万anchorから開始、残り約4時間）→ garden → room → Phase B。
- tmux `e003`：`seed1`（公式設定・seed 1）。
- tmux `e004`：E003 `seed1`の終了後にStage 1（F2 seed 0/1、F1 seed 1）。
- tmux `pilot0-watch`：bicycle・garden・roomのE001が終わり次第Pilot 0。

## 次にやること

- `seed1`の結果をE003へ追記（公式設定・別seedで崩壊が再現するか）。
- E004 Stage 1の判定と、選択規則に従ったStage 2の投入。
- bicycle・gardenのPilot 0が揃ったらG1を判定し、3案の扱いを研究計画に反映する。
