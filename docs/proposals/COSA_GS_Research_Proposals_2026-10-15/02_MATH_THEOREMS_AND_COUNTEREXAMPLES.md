# 成立条件・反例・情報理論的な限界

この文書は3つの設計を「うまくいくはず」という主張から、**反証可能な数理仮説**へ格上げするための重要補助資料。式は近似の前提を明記する。

## Orbit-GS：成立する定理と成立しない期待

### 定理O1（RendererのFloat等価性）

First layer `W_f f + W_v v + b` を持つ固定共有MLPに対し、可逆行列Tで`y=Tf`,`W'_f=W_fT^{-1}`と変換すると、**実数演算で**First layer前活性およびその後のネットワークは等価。対象がOpacity, Color, Covの3頭であれば3つすべてに実施する。Positional embedding等Featureへの他経路がある場合は別途対応。

### 反例O2（等方量子化雑音で直交変換は画質改善しない）

近似として `Cov(ε)=σ²I`, `Q^TQ=I`、画像Jacobian `J`は量子化前Featureに関するものとする。

\[
E||JQ^Tε||²=tr(JQ^Tσ²IQJ^T)=σ²tr(JJ^T).
\]

つまり**任意の直交Qで同じ**。`Q`を学習するだけで画質が良くなるとの主張は、この理想条件下で反証される。

必要な非対称性は `Δ_j`の違い、非等方ノイズ、重み量子化、またはFixed/Factorized Contextの制約。したがって**per-channelΔを入れた対照群が中心**。

### 定理O3（直交変換でjoint differential entropyは不変）

Jacobian determinant `|det Q|=1`なので、連続分布 `h(Qf)=h(f)+log_2|det Q|=h(f)`。理想joint codingなら情報量は減らない。Channel Factorization Gapや量子化誤差を低減することが具体的な目的。

### Quantizer degeneracy

非直交Tを許すと、軸を縮小し見かけ上のFeature振幅やRateを操作できるが、逆行列を吸収した`W'_f`が巨大になり、FP16精度劣化・レンダリング悪化が起こり得る。これは真の圧縮利得ではない。Orthogonality又は`κ(T)`正則化と**folded weightの実FP16評価**で防ぐ。

### Conditional vs global covariance

`Cov(f)`をKLTしても、`Cov(f−μ(c))`が対角化されるとは限らない。DecoderがContextからConditioned Meanを予測した後のResidual統計を検査する。`c`が変わるなら共分散を固定特徴抽出の結果として解釈できない。

---

## ReCo-GS：辞書が勝つ条件と見せかけの利得

### Rate inequality

Region jの直接符号長 `R_C(j)`, prototype residual mode `R_P(j,m)`, dictionary template cost `R_D(m)`、使用Index/Mode/Style/Pose Side bits `S(j,m)`とする。全体では

\[
R_{ReCo} = R_{shared} +\sum_{m\in D} R_D(m)+\sum_j\big(R_P(j,m_j)+S(j,m_j)\big)
\]

であり、単に `R_P(j,m)<R_C(j)` が真でもDictionary全体が得とは限らない。

固定の同品質条件においてPrototype mが正味のRate利得を持つ必要条件は
\[
\sum_{j∈J_m} [R_C(j)−R_P(j,m)−S(j,m)] > R_D(m).
\]

**ただしRegion同士のRendered Distortionが独立でない**ため、Dも変わる場合は局所の差だけでは十分でない。実Scene Image Lossで評価する。

### Encoder-only oracle trap

Encoderは全Scene Featureを知るので、例えば視点に最適なRegion Matchを選べる。しかしDecoderは復号されたAnchor座標とTransmitされたSide Infoしか知らない。Oracle Matchingで得た10%節約を報告しても、そのMatching Indexを送るのに12%増えるなら失敗。

### Dictionary duplicating z

COSA 4-channel Latentが既にArea固有の情報を送っている。新Prototypeで`z`から予測できる構造を再送すると総Rateは増える。ReCoの最適化対象は**zの再学習も含む**。Ablation `fixed z`, `retrained z`, `z reduced`, `no z`。

### Unshared natural scenes

Regionの見た目が人間には似ていても、Anchor offsetsやMLP latentに一致した分布がなければResidualコストが大きい。強い前提条件：`mutual information(Region, Prototype | COSA context)`の存在（式上の情報量推定は実際には非常に難しい）。まずEncoder-only oracle gainを**上限診断**として測り、Side-cost込みで確認する。

---

## SetCOSA：Permutationそのものにビット利得はない

### 定理S1（Pointwise RendererのPermutation equivariance）

`h_i=F(f_i,v_i)`、`a_{ik}=G(h_i,o_{ik})`なら、同一`G`と全体`h_i`に対してK個のOffsetsへPermutationπを適用すると、出力属性も同Permutationで移動する。Gaussianの集合は変わらない。

### 反例S2（固定Output Slot）

`a_{ik}=G_k(f_i,v_i)`は`o_{ik}`と対になっている。Offsetだけを`o_{i,π(k)}`へ移動し、`a_{ik}`は元のままにすれば、一般に別のGaussian集合になる。正しいPermutationは、Output Heads・Offset・Mask・Entropy HeadのSlot出力全てへ作用させる必要がある。

### `log2(K!)` 誤読

K個のラベルの自由度は最大 `log2(K!)` bitsに相当するが、**必ずそのぶんCOSAのBitstreamに含まれているわけではない**。既存のスロット分布が決定的ならラベルエントロピーは0。Permutationsが確率的に等確率で、かつラベルが完全に冗長なときのみラベル削除による情報量削減があり得る。

### Occupancy loss / bounds

K点のLocal GeometryをOctreeでEncodeすると、Depthごとに少なくとも占有Branch表示が必要。Kが10程度で独立に散らばるなら、連続Offsetの条件付きGaussian圧縮より重い場合がある。Grid Resolution, Origin, ScaleをAnchorから正しく導出するかHeaderへ保存。MultiPoint/SameLeafではMultiplicityを正確にEncodeする。

### Appearance expressivity–FPS tradeoff

固定Slot Headでは`K×A`出力を1 Anchor評価、Slot-free HeadではShared latent trunk + Per-Gaussian Head。Pointwise化に伴う容量損失を補うためHeadを拡張すればFPSが低下する。成功条件は**Geometry Coding利得 - Head/Side bytes**がプラス、しかも画質が維持されること。単なるRenderer再設計によるPSNR向上は別の貢献。

---

## 3案に共通する一般原理

**A. True Rate**：`R_total = R_streams + R_weights + R_header + R_side`; 各項目はdisjoint。Coderの実長に置換し、予測 `-log2p` だけで結論を出さない。

**B. Causal Decode**：`P(symbol_t | decoded_{<t}, side_stream_{<t}, fixed_params)` のみ合法。Encoder-only teacher/neighbor matchingを確率予測へ使うにはSide Info化が必要。

**C. Distortion coupling**：3DGSのAlpha compositingや遮蔽によりlocal Geometry/Feature変更が他のGaussianの描画結果に影響する。Dは基本的に**Global rendering objective**で評価。

**D. Novelty != SOTA**：新原理を見せてもR–Dが下回れば最高圧縮性能モデルという主張は不可能。逆に良いR–Dが出ても既存モデルの学習Budget増加やRenderer容量増加では科学的新規性は弱い。
