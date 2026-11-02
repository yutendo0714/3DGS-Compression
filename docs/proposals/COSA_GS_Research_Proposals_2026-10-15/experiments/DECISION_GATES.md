# Go / No-Go ゲート（研究マネジメント）

**注意**：下記の数値は研究戦略上の**任意の目安**であって改善幅の予測ではない。目安自体に科学的必然性はない。

| Gate | Orbit-GS | ReCo-GS | SetCOSA |
|---|---|---|---|
| **G0：数学的成立** | QとFoldによりFloat出力が許容誤差内、Qは直交 | Decoder可用座標だけでBlock分割再現 | 固定Slotの不正Permutationを排除、Slot-free出力が集合同変 |
| **G1：源泉の存在** | Factorized residualに意味あるTC、FP16 Foldで破綻なし | 繰り返しRegionのNet MDL savings>0 | K分布に偏りがありDirect以外のgeometry codingが実際に効く |
| **G2：機能する最小モデル** | 1 sceneで実Bitstream+Image品質改善 | Predictor+Residual+Modeが1 sceneの全体Rate改善 | Shared Headが画質・FPSを保ち、Geometry codecが改善 |
| **G3：再現** | 3 scene×3 rateのPareto利得 | 同じRegion類型で再現、反復の少ないsceneでFallback | 低/high rate双方でcodecが勝つ、FPS低下が許容 |
| **G4：論文** | COSA/KLT/SALVQとの同予算競争 | SCION/COSAとの高Rate BD-Rate比較 | Set Encoder性能 & Renderer capacityの寄与を明確に分離 |

## 判定ルール例

- G1で理論Upper Bound（辞書コスト/符号情報込み）が微小な場合、G2に進まない。
- G2で `−5% Actual Total Rate @ matched PSNR` 以上など明確な効果を暫定Go基準とし、それ以下でも斬新な低Decoder複雑性という独立成果があるなら理由を記録。
- G3で1 sceneしか改善しないなら、Scene-specific successとして分析し「一般的にSOTA」と主張しない。
- G4では**統計的な信頼区間と公平な学習予算**、新規性の正直な説明を必須条件とする。

## 仮説を積極的に潰す否定的診断

### Orbit

1. Gauge matrixを固定したままFeatureとMLPを充分にRD訓練すると元COSAが追いつくか。
2. Feature entropy headの表現力を増やすだけで効果が消えるか。
3. FP16 FoldのRendering誤差が可逆Gaugeの数学的不変性を覆すか。
4. 学習可能QがKLTに勝たないなら、正則化と座標適応以上の新規性がない。

### ReCo

1. Prototype dictionaryのIndex bits/Weight bits込みNet savingsは正か。
2. Repeated objectに有利でBicycle/Bonsai等で完全に無効化されるか。
3. `z_i`を縮めると辞書利得が出るだけで、総ビット数が変わらないか。
4. DecoderがRegion Style/Matchingを本当に再現可能か（Encoder-only oracle対照との差）。

### Set

1. Shared Rendererが異なるOffsetに近似したAppearanceしか生成できずPSNR低下しないか。
2. `n_offsets=10`でOctreeのフラグがコスト過大か。
3. Per-gaussian Headに容量を足すほどFPS・モデルサイズが増えるか。
4. 既存COSAのDirect Gaussian Offset符号化が十分で、Mode選択によるside bitsで逆転しないか。

## 各案の論文主張を弱める場合

- Orbitの効果がFP16 Foldの丸め誤差補償だけなら、"a numerically robust renderer reparameterization"と正直に位置付け。
- ReCoがシーンの人工反復領域でしか効かない場合、"structure-adaptive codec"として利用条件を明記し、普遍的SOTA主張を控える。
- Setの価値がRendering FPSではなく可変粒度Geometryである場合、古いCOSAとFPS公平比較を守って論文目標を変える。
