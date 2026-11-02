# Orbit-GS：Rendering-Equivalent Quantization-Optimal Coding

**位置付け**：COSA-GSのAnchor FeatureとRenderer MLPの関数等価性を使い、**実際の符号長 + 量子化後レンダリング歪み + 量子化済み重みコスト**を最適化する研究提案。Gauge操作単体には情報理論的な利得はない。現時点で**性能未測定**。

## 1. 曖昧な主張を排除する

**誤**：任意の可逆行列でFeatureを回転すれば、エントロピーが必ず減る。  
**正**：Joint probabilityを完全に符号化できるなら単なる可逆Reparameterizationは情報量を変えない。利得は有限容量の**Factorized Gaussian Context**、**チャネル別Quantization**、**実数→整数への誤差形状**、**有限精度重み**という制約条件からのみ生まれる。

**誤**：Gaugeを追加すると3DGSの表現能力が上がる。  
**正**：正則化のない同等な全結合MLPのFirst LayerにはGaugeを吸収できるため、FloatでのFunction classは同一。学習パラメータを単に再ラベルするだけでは改善にならず、**圧縮目的の最適化経路・量子化**が研究対象。

## 2. 厳密な等価変換の証明

COSA `mlp_opacity`, `mlp_cov`, `mlp_color`はFeature `f_i∈R^C`、視点方向 `v_i`、場合によりdistance `d_i` の連結をFirst Linearで処理する。任意の `Q∈O(C)` を導入し、

\[
 y_i=Q f_i,\quad W^{(a)}_{f,new}=W^{(a)}_f Q^T,\quad a\in\{opacity,color,cov\}.
\]

`W_{v}, W_{d}, bias` は変えない。`W_{f,new} y_i +W_v v_i+b=W_f f_i + W_v v_i +b`。以降のActivation、Second Linear、Outputも同一であり、**未量子化・実数演算の推論**では同じGaussian集合となる。

**成り立たない条件**：Featureが他の場所で（例えばOffset予測）Renderer以外に入力されるように改変した場合、それら全経路も同じ同値変換に対応させる必要がある。FP16に変換すると丸めにより厳密なbitwise不変性は保証されない。`Q` を量子化後 `y` に逆変換してから**旧MLPを使う**と、`Q`をDecoderに送る必要があり、ここで想定するゼロ追加Transform演算ではなくなる。

## 3. Feature確率モデルにおける利得の境界

`c_i` はCOSAのDecoder可用Anchor Context。元COSAのFeatureモデルはチャネル独立：
\[
q_\theta(f_i\mid c_i)=\prod_{j=1}^C \mathcal N_\Delta(f_{ij};\mu_j(c_i),\sigma_j(c_i)).
\]
`\mathcal N_\Delta`は離散化Gaussian PMF。

Entropy proxyとしてResidual `e_i=f_i-\mu(c_i)` の条件付きGaussian共分散 `Σ_{e|c}` を考える。連続Gaussianの理想的な独立符号化上のTotal Correlationは
\[
TC=\frac{1}{2}\log_2\frac{\prod_j\Sigma_{jj}}{\det\Sigma}.
\]
これは**潜在的改善余地の粗い代理指標**であり、実Codecの上限でも保証値でもない。`Q`で`Σ`を対角化できると理想GaussianのFactorization Gapが下がり得るが、別のチャネルの量子化歪みと予測手法は変わる。条件付き平均 `μ(c)` を新空間に再学習する必要がある。

**測定推奨**：Raw covarianceに加えて、Rate weighted by per-channel Gaussian `scale_index`, Quantized-symbol entropy、Conditional residual covariance、Rendering Jacobian sensitivityを測定。単一のグローバルKLTで条件付き分散がそろうとは限らない。

## 4. 主提案：Gauge-RD Quantization（RGOQ）

### 4.1 Parametrization

(1) `Q=Π_{l=1}^L H(v_l)` とする。Householder `H(v)=I-2vv^T/(v^Tv)`。数値的に `||v||>eps`。  
(2) より高速な候補：Cayley transform `Q=(I-A)(I+A)^{-1}`, `A=-A^T`。-1固有値の制約がある。  
(3) 対照群：identity、fixed PCA/KLT、Gaussian random Q、learned Householder。

**Gauge matrix保存不要**：`W_f Q^T` をRendering MLPのFirst LinearへFold。別途保存するのは変換後の`y`とFold後のMLP重みのみ。

### 4.2 Quantization-aware objective

Feature symbol `k_{ij}=round((y_{ij}-\mu'_{ij})/\Delta_j)`、再構成 `\hat y_{ij}=\mu'_{ij}+\Delta_j k_{ij}`。`c_i` から `\mu'`, `σ'` を予測し、EncoderとDecoderで完全一致させる。チャネルステップは `Δ_j=softplus(a_j)+\epsilon`。グローバル固定値のCOSAに対する拡張。`Δ` のビット列コストを含める。

\[
 L = D_{render}(R(\hat y;\theta',X), I_{GT})
 +\lambda\big(R_{geom}+R_{latent}+R_{mask}+R_{offset}+R_{scale}+R_{feat}+R_{weights}+R_{meta}\big).
\]

`D_render`は元COSAのL1+SSIM構成に合わせる（初期検証）。`Q`が変わるたびに重みを実数Foldするため、グラフ上で `W'_f=W_f Q^T` と計算し、Feature quantizerを通したレンダリングに逆伝播する。既存`W_f`も同時に学習すると等価再パラメータ化による識別不能性が生じるため、**まず元Renderer重みと生Featureをfreezeし、Q・Entropy・Δだけ最適化**。次段階で小LRのRD fine-tuning。

### 4.3 Rendering-aware sensitivity（主要な理論的主張）

画像のFeature Jacobian `J_i=∂I/∂f_i`を局所線形化すると、量子化歪みを
\[
D_i \simeq E[||J_iQ^T\epsilon_i||^2]
= tr(H_i Q^T C_{\epsilon,i}Q),\quad H_i=J_i^TJ_i.
\]
と近似する。`C_ε ≈ diag(Δ_j²/12)` は**一様・独立・小誤差**の場合のみ。`Q`が小固有値方向へ粗量子化を割り当てるよう最適化。

**注意点**：複数Anchorが同じPixelに寄与するため、真のTotal Distortionでは`δf_i^T J_i^T J_k δf_k`という交差項が現れる。したがって`Σ_i tr(·)`はblock diagonal surrogateでしかない。最終学習は**実レンダリング誤差**で行い、感度補助は初期化・正則化に限定する。

**さらに注意**：`Q`の行き先がFeature全体の単一グローバル変換なら、シーン内でAnchorごとに異なるレンダリング感度に同時に適合するとは限らない。地域別`Q_region`はDecoderへIndexや変換重みを送る必要があり、そのままでは同じRendering MLPを全Anchorで共有できない。第一案で地域別Gaugeは採用しない。

### 4.4 FP16 network weight rounding as rate–distortion term

COSA Integer版のRendering MLPsはFP16保存。`W'_f= W_f Q^T`の浮動小数点Fold後に `quantize_fp16(W')`される。この差が画像歪みを増やし得る。LossのForwardにFP16 fake quantizationを入れ、`R_weights`はテンソルの実bytes（仮に32-bit scaleを追加するならそれも）として測定。Weightsは既存同shapeならサイズは原則同一だが**数値誤差の方向が違う**。

## 5. Encoder / Decoder完全仕様

**Encode**：anchor/latent/position/offset/scaleはCOSAと同じ。COSA contextから `μ'_f(c),σ'_f(c)`算出。`y=Qf`を各Δで量子化し、Integer Gaussian coderで`feature symbols`符号化。FoldされたRenderer重み `W'`を保存。`Q`と元`f`は保存しない。

**Decode**：COSA従来の順序でgeometry/latent/attributes復号。`μ'_f(c)`と`Δ_j`から `\hat y`再構成。RendererのFirst LinearにFoldされた`W'_f`を使う。旧`f`は復元しない。`Q`がなければ式は `W'_f\hat y`のみで完結。

**Causal safety**：`feat_context_entropy`がCOSAの元Featureに依存しないことを保持する。Context頭部のパラメータはQATInteger化し、`Δ_j`はInteger decoderでもEncoderと一致する固定小数点/正確なscale表現にする。

## 6. GitHubコード統合案

- `scaffold_codec/model.py`: `gauge_mode`, `trainable_householder`, `feature_ste_quantization`, `feat_context_entropy` returns C-channel means/scales for y; `compute_attr_bits`をRate-aware転換。`coded_model_bits`にΔ_jと付加パラメータ費用を追加。
- `scaffold_codec/renderer.py`: 特別なGauge実験中は`generate_neural_gaussians`に `feat`を`y`として渡し、MLP First Layerを`W'`として用いる。最終Fold後は原Renderer無改造。
- `scaffold_codec_int/model.py`: `CODING_SCALES`を32個チャネル対応に変更、Stream Formatに`feat_step[32]`を追加、`quantize_residual`と`reconstruct_float`にVector Δサポート（Integer overflow / exactness unit test）。
- `scaffold_codec/train.py`: `--gauge_freeze_steps`, `--gauge_rd_steps`, `--gauge_householders`, `--lambda_rate`、checkpoint再現。
- 最小実装においては**最初からInteger版を壊さない**。`model.py`のFloat学習→fold→実`compress()`で1 scene検証→初めてQATInteger移植。

## 7. 反証実験（必須）

| 対照群 | 固定される条件 | 潰したい誤解 |
|---|---|---|
| COSA original | 元の訓練budget | 真の基準 |
| COSA extra-steps | 同じ追加訓練時間/GPU予算 | 単なる学習延長 |
| COSA + per-channel Δ | Gaugeなし | 主利得が量子化精度だけではないか |
| COSA + KLT + entropy retrain | 特徴変換固定 | 単なるKLTではないか |
| Gauge Q + scalar Δ | Per-channel量子化なし | Transform単体の効果 |
| Gauge Q + per-channel Δ | same settings | 相乗効果 |
| Full + Jacobian proxy | Same GPU time | 感度補助が必要か |
| Full after FP16 fold | Real Bitstream | 理想化でないか |

### 必ず記録

`PSNR, SSIM, LPIPS, Total MiB, Feature bytes, NN bytes, encoder/decode time, Q-fold error, W-fp16 error, Bit-exact symbol test, per-channel standardized residual covariance, Conditional TC proxy`。

## 8. 成功条件・失敗条件

- **成功の強い形**：KLT＋per-channel Δ＋COSA追加訓練と同じ時間・モデルサイズに対し、複数Rate・複数Scenesで明確な実Bitstream利得。MLPの実行時間は原則変化しない。
- **失敗の形**：元のCOSAを同程度Fine-tuneすると差がなくなる。またはGainがFeature残差プロキシでしか見られず、実R–D差がない。
- **新規性の壁**：GaugeQuant、SHTC、SALVQの結合に過ぎないとみなされる危険。**3DGSのRenderer同値類と画像Jacobianによる符号化座標最適化を統一した結果**を論文に示す必要がある。

## 9. さらに攻める拡張（第二段階）

- `Q`だけでなく**非直交な可逆`T`**を使用し、`condition_number(T)`を正則化。Noise amplificationとFP16 weight overflowは大きな懸念。基礎研究後に検討。
- Feature変換に加え、**MLPの隠れ層内のNeuron permutation / scaling gauge**も共同活用。ただしReLUは正スケールの対称性があるがGELUは一般に同様の正斉次性がないため、対象layerを厳密に制限。
- `Q`を単純に学習するのではなく、Entropy & curvatureの**解析的な初期化**を設計。Distortion matrixとResidual covarianceの同時対角化は近似対象として魅力的。

## 10. 推奨判断

理論のテストは比較的容易。**「Gauge QなしCOSA + Δ」と「Qあり」を同一訓練予算で比較すること**を最初のGo/No-Goとする。Qを加えただけで達成できる改善量は未知であり、大幅改善を約束するものではない。
