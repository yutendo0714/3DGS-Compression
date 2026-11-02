# ReCo-GS：Rate–Distortion Optimal Residual Instancing

**位置付け**：COSA-GSを強力な直接符号化Fallbackとして保持しつつ、Scene内の再利用可能なAnchor集合／局所Feature分布をPrototypeとして一度だけ送り、各Region固有の**残差・選択モード・例外**をEntropy Codingする。高リスク・大幅改善を狙う提案。**SCIONとの先行研究衝突が大きい**。

## 1. 新規性監査を正面から扱う

SCION (Koch et al., NeurIPS 2026, arXiv:2610.02322) は既に**3DGSを共有Gaussian Primitive + 軽量Instanceで再表現**しており、1.2 MB級のSceneも報告する。「Gaussian群の再利用」「ローカルPrimitive辞書」は独立した新規性にはならない。SymGS (AAAI 2026) は反射対称性、CRP-GS (TIP 2026) はAnchor間の対応／共有Priorを使う。

本研究の差分候補は：
1. **COSA-GSのDecoderで再現できるGeometry Contextに結び付けたResidual Prediction**（Prototypeとは別に元COSAの強いContextも保持）。
2. **高品質モードへ段階的に残差を追加し、R–D Envelopeを直接最適化**。ベースの再利用表現と高忠実度分布を区別する。
3. **Prototype dictionary の成長・利用・廃止を実符号量で判定**。辞書・姿勢・index・例外全て計上し、必要なら直接Codecへ戻る。
4. **Decoder-deterministic partitionとindex/alignment量子化**。Encoderだけが知る対応付けを無償でDecoderに仮定しない。

これでも査読上は「SCION + residual coding のengineering」とみなされる可能性がある。**統一されたMDL割当・生成Contextの条件付き確率モデル・高PSNRでの大きなR–D改善**を実証して初めて強い。

## 2. 2段階実装：まず座標は変更しない（ReCo-A）

### 2.1 Decoder-deterministic region partition

整数化済みCOSA Anchor座標 `q_i∈Z^3` をGeometry Octreeで従来通り復号。`block_id_i = floor(q_i / B)` を各軸で計算し、Block内をMorton順で並べる。**Block IDと順序は完全にDecoder可用**。`B`はglobal config/ヘッダで共有する（通信コストを忘れない）。

領域集合 `P_j={i: block_id_i=j}`。Block内の正規化座標 `u_i=(q_i-center(P_j))/B`をPrototype Predictorへ入力。centerは復号済み座標だけから決定する。

**なぜ意味があるか**：Region分割やAnchorsへの連続IDを大量に送る必要がない。エンコーダでだけ利用するSemantic Clusteringに依存しない。欠点は回転した繰り返し構造がBlock境界を跨ぐこと。Adaptive partitionは後段で検討しSplit Flagを符号化。

### 2.2 Shared prototype predictor

辞書 `D={T_1,...,T_M}` を1 Scene当たり1回格納する。`T_m` は最初は小さなLatent `d_m∈R^L`でよい。Decoderに保存した共有MLPを使い、
\[
\tilde f_i=G_f(u_i,d_{m_j},a_j,c_i),\quad
\tilde o_i=G_o(u_i,d_{m_j},a_j,c_i,r_i),
\]
を予測。`c_i` はCOSA geometry + quantized Anchor Latentから**符号化前後同じ**値で作る。`a_j` はRegion Style Code（量子化して別ストリーム）。`r_i` は既復号 Position Scaling。`D`, `G`, `m_j`, `a_j`は**Residual decoding以前**に復号する。

第一実験では `G_f`,`G_o`は `(u_i,d_m,a_j)` のMLP（2-layer 32/64 hidden）。重いCross Attentionを初手で使わず、その後の上限探索で使う。学習済みPrototypeをDecoderに送るためCodebookコスト `M*L*quant_bytes` + MLP weightsを含む。

### 2.3 Residual entropy

直接COSAのFeature meanを `μ_f^C(c_i)`、提案Predictorを `\tilde f_i` とすると、
\[
\mu_f^{ReCo}(c_i,d_{m_j},a_j,u_i)= \mu_f^C(c_i)+\Delta\mu_f(u_i,d_{m_j},a_j,c_i).
\]
`Δμ`は小MLP。`\tilde f_i`を無条件で加算するより、**残差分布のGaussian mean/scale indexを直接予測**すると、COSAとの因果順序を保ちやすい。

Feature symbol `k_{ij}=round((f_{ij}-μ_{f,ij}^{ReCo})/Δ_f)`。COSAのZero-mean Discretized Gaussian coderにより符号化。復元は `\hat f=μ^{ReCo}+kΔ`。Offsetも同様、`p(\hat o_i\mid c_i, \hat r_i, m_j,a_j,u_i,mask_i)`。

**困難な点**：COSAの`z_i`はFeatureとOffsetを共通に予測する強力な4ch Latent。辞書と競合し、Prototype追加でもRateが改善しないかもしれない。Ablationでzを凍結・低容量化・削除する各群を比較。辞書から既に予測可能な情報をzが重複して送るなら、**zのレートも含めて再最適化**が必要。

### 2.4 Mode coding（直接 vs ReCo）

Region `j` に `mode_j∈{DIRECT,PROTOTYPE}`。`DIRECT`では元COSA Attribute Codeを送る。`PROTOTYPE`では`ID, style, pose(optional), conditional residual`を送る。Region ID順にModeをArithmetic encode。**学習時はSoft Assignment/Gumbel/STを用いても、最終Codeはhard symbol**。

\[
R=R_{coord}+R_z+R_{mask}+R_r+R_s+R_{direct}+R_{dict}+R_{proto\_id}+R_{style}+R_{pose}+R_{residual}+R_{mode}+R_{weights}+R_{header}.
\]

比較は**Total**で行い、`DIRECT`でもモードにかかるHeader等のコストで元COSAをわずかに上回ることがある。絶対的な「決してCOSA以下にならない」保証はできない。プロトタイプ1つも選択されないときはモード拡張を送らない**Global fallback bit**方式なら上乗せコストを抑制できる。

## 3. Rate–Distortion Grammar Growth（重要な新しいアルゴリズム）

`R_dict(T_m)` を新Prototypeの保存費用、Region `j` への適用で減る符号量を `ΔR_{jm}=R^direct_j - R^{template}_{jm}` とする。

**利用条件**：`Σ_{j∈J_m} ΔR_{jm} > R_dict(T_m) + R_overhead(J_m)`。ただし`ΔR`は同歪み制約で比較する。Dが変わる場合はRD Lagrangianで判定：
\[
\Delta J_m = \sum_{j\in J_m}[(D_j^C+\lambda R_j^C)-(D_j^{G,m}+\lambda R_j^{G,m})] - \lambda R_{dict}(T_m).
\]
Local Distortion近似は遮蔽などのCross-region couplingを無視するため、最終的には**scene-level Dを計算して候補を再審査**する。

### Dictionary成長手順

1. Geometry/feature近傍で候補Region対を収集。回転・移動を仮に揃え、Teacher Attrの局所構造を比較（Encoder-onlyでOK）。
2. ベースCodec + 小Codebookで最適化し、各Regionの`ΔJ`を推定。
3. 未符号化のPrototype Candidateごとに `net gain = summed RD saving - dictionary bytes`を算出。
4. Positive net gainのみ追加。`net gain ≤0` は捨てる。
5. Affected Regionsのmode/indexを最適化し、残差Likelihoodを再学習。
6. 実Bitstreamで正味利得を検証して維持・除去を決定。計測コストが高い場合はProxyで候補上位だけ実コーデック検証。

この工程はMinimum Description Length (MDL) の表現。局所の予測MSEではなく**何byteを送らずに済むか**で共有辞書の規模が決まる。

## 4. Pose & deformation：最初から連続SE(3)を全面導入しない理由

Prototypeを幾何的に回転して`o_{i,k}`を再利用すると、回転後のOffsetがCOSAの`r_i`（Scalar）と整合することを確認する。Color/Opacityは視点に依存するため、局所方向 `v_local=R_j^T v_world`を入力しなければAppearanceが一致しない。各Regionごとに`R_j`を保存するコストが高い。

**ReCo-A**：Anchorは固定、Prototypeは主にAttributeを予測。Pose=identity、Local coordinateのみ。成功を確認してから。

**ReCo-B**：Pose候補を少数の量子化したrotation（例：24 cube orientations）に限定し、`pose_ID`を短く送る。任意回転は後段拡張。3D rotationに伴うGaussian Quaternion transform、Covarianceの `Σ_world=RΣ_local R^T`を正しく適用。

## 5. Stage B：Anchor座標も予測するReCo-B

ReCo-Aは属性符号化だけなので、低Rateで増えるGeometryの比率には効かない。Stage Bで座標も送りにくくする。

`\tilde q_{j,k}=quantize_grid(R_j \delta x_{m,k}+t_j)`。残差 `δq=q_{matched}-\tilde q`、追加Anchor `birth`, 非使用Template Point `death` を符号化。シーンAnchor数の変化が許される設計。

### Decoder reconstruction order（厳守）

1. global header → Prototype dictionary・network → Region bounding grid・region IDs。
2. Region mode/instance+poseを復号。Template Anchorsの`\tilde q`を生成。
3. `birth/death`/matching representation/coordinate residualを復号し `q_i`を確定、collision handlingを行う。
4. `q_i`をMorton順へ再整列（再整列アルゴリズムを仕様固定）。この時点で**COSA geometry context**が生成できる。
5. Anchor Latent, scaling, prototype-conditioned feature/offsetなどのAttrを復号。
6. Sceneをレンダリング。

Encoder側のHungarian/OTのMatchingはDecoderに同じ結果が伝わらなければ役に立たない。`matching index`は符号化するか、`Template点`と`復号後点`の座標から**決定的なルール**を設定。原則、初期案は`ReCo-A`に限定。

### Stage Bの予期せぬリスク

- COSAのAnchor Grid座標に同一点が生まれ、区別不能／同じCellへ複数Anchorが衝突する。
- 学習済みGeometry contextが`q_i`の集合に適合せず、Anchor Latent Rateが増える。
- 複数Region跨ぎのAnchorの対応と生成順序が非自明。
- 新Decoderが極端に長くなり、COSAの高速復号を失う。

## 6. 学習方法：3-stage warm-start

**Stage 0 Baseline**：COSAの`15K scaffold + 30K RD`を再現し、Teacher属性、Entropy Context、ビット配分を保存。

**Stage 1 Offline MDL Pilot**：RegionについてEncoder-onlyクラスタを作り、固定Prototype・linear/MLP predictor・Residual CodingのTotal Bitを仮計算。全Regionの直接Coding Bitsが最低ライン。Prototype costを必ず入れる。

**Stage 2 RD Scene fitting**：まず座標とRenderer固定、Encoder-only `D`, `a`, モードを最適化。その後Feature/Offset/Rendererを低LRで再調整。Rateに辞書重みやモード/スタイルの推定Bitsを含める。

**Stage 3 Hard Mode+Integer Codec**：Prototypeを固定小数点またはFP16で保存、NetworkはCOSA Integer QAT推論へ置換。Bitstreamにdictionary/indices/residual streams追加。Decoded Contextでprediction equalityを検査。

## 7. 実装上の「本当に難しい部分」

- `scaffold_codec/model.py`：座標Context取得後、`region_partition`、`region_mode`、`dictionary_encoder`、`prototype_context`を挿入。Feature/Offsetの`mean/scale_index`予測へ結合。`compress` と `decompress` のstream layoutを両方更新。
- `scaffold_codec_int/model.py`：`ENTROPY_MODULES`へ新Prediction Moduleを入れてQAT Integer化。float `torch.softmax`/nearest neighbor探索をDecoderで実行しない（reproducibility）。
- `scaffold_codec/train.py`：mode loss, dictionary cost, prototype-usage tracking, hard training stages。
- `scaffold_codec/renderer.py`：Stage Aでは**触らない**ことが重要。Stage Bは座標と見かけ属性が正しく復元できてからの話。

## 8. Bitstream仕様（ReCo-A）

```
header(version, method=recoA, block_size, dictionary_K, limits)
renderer_weights_and_cosa_entropy_weights
geometry_stream, anchor_latent_streams, position_scaling_stream, masks
prototype_network_weights, prototype_vectors[M,L]
region_ids_derived_from_geometry  # deterministic, 原則別送なし
region_modes[regions]
prototype_IDs[prototype_regions]
region_style_codes[prototype_regions]
[optional pose_indices]
feature_residuals_or_direct_feature_stream
active_offset_residuals_or_direct_offset_stream
scaling_stream
```

重要：順序がCOSA原版と異なっても、offsetの確率を生成する前に**position scalingが復号済み**であること。Prototypeの特徴予測にAnchor Latentが必要なら、必ずlatentの次にPrototype contextを計算すること。最後にDecoder-sideのみで復号できる統合テストを作る。

## 9. 研究実験の中心

| 実験 | 何を区別するか |
|---|---|
| COSA original vs COSA+extra training | 学習予算の寄与 |
| k-means VQ単一Anchor | 既存のFeature辞書効果との差 |
| Independent block MLP residual | 単なるSpatial Contextとの差 |
| Prototype-only (no residual) | SCION型の共有だけの能力 |
| Prototype+Residual (no mode) | Residual利益と失敗シーン |
| Prototype+Residual+MDL mode | 逃げ道の重要性 |
| SymGS-style reflected candidate | 対称性だけで十分か |
| Prototype-conditioned mean only vs mean+variance | Contextの分布予測の必要性 |
| Region block sizes 4/8/16/32 | 分割コストと対応率 |
| dictionary `M` 8,16,32,64,128 | codebook overhead最適点 |

## 10. Killer experiment：SCIONのある今、これが出ないと続けない

**同じPSNRの高忠実度領域**で、`COSA`, `COSA+Kmeans VQ`, `prototype-only`, `prototype+residual`, `prototype+residual+MDL` の各実Byteを比較。まず`bicycle`（繰り返し構造が少ない自然混在）と`room`系の反復人工構造を含むSceneを2例。

成功への条件：PrototypeがネットRate改善を生み、低〜高Rateで直接モードの割合が変わり、SCION型Prototype-onlyが粗い表現になる領域でも、Residual CodingによってディテールをRecoverできる。**必要以上に万能性を主張しない**。

失敗への条件：Modeの>90%がDIRECTまたはResidual単体が高コスト。辞書を無制限に増やすとFalse gainが出ても、R_dictを入れたら総符号長が増える。COSAの4ch Latentが既に辞書の情報を低コストで表現している場合。

## 11. 他タスクから追加で持ち込み得る高度案

- **Bits-back MDL / Bayesian dictionary**：共有Prototypeの事前分布を符号化し、事後推論まで含めたdescription lengthで辞書の過学習を防ぐ。ただし実装難度大。
- **Unbalanced OTによるPartial Prototype Matching**：無効Anchorや例外Anchorを許す。Soft transport planはEncoder-only training；decoderで必要なdiscrete matchingは必ず送る。
- **Sparse superposition / Local NeRF-style residual function**：Pixel lossに敏感な場所だけSparse residualを送る。Sparsity mask/coefficientsの側情報を含める。
- **Progressive residual layers**：Base dictionary → residual 1 → residual 2 のScalable Bitstream。PCGS/GoDe等との差別化必要。

## 12. 論文の可能な中心貢献（達成すれば）

> A rate–distortion-optimal residual instancing framework that **discovers when structural reuse beats direct coding**, sends decoder-reconstructible scene programs, and codes high-fidelity Gaussian attribute innovations with a cross-platform reproducible conditional entropy model.

この形なら「3DGSで辞書を初めて導入」等の誤った新規性主張を回避できる。新規性の最終判断は2026年10月15日時点の調査に限られ、未発見研究による重複は残る。
