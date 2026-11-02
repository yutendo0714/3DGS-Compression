# COSA-GS：原論文と公開コードから固定すべき基準仕様

**根拠**：[arXiv HTML](https://arxiv.org/html/2609.30245)、[GitHub](https://github.com/pengpeng-yu/COSA-GS)。パスは2026-10-15に確認した公開デフォルトブランチ。コードが更新されれば行数・APIは変わる。

## 概念表現と符号化因果関係

Anchor `i` は `x_i∈R^3`, `z_i∈R^{4}`, `f_i∈R^{32}`, `r_i∈R`, `o_i∈R^{10×3}`, `s_i∈R^3`, `mask_i∈{0,1}^{10}` を持つ（デフォルト）。

Gaussian center：`p_ik = x_i + exp(r_i)*o_ik`。

1. 量子化されたAnchor座標をOctree符号化し復号可能にする。
2. 復号済み座標から `geometry_context = anchor_coord_encoder(norm(x))` を生成。
3. `anchor_latent_entropy` の各stageはそれ以前に復号されたチャネルに条件付けて1次元を復号。Anchor間は独立に処理できる。
4. `anchor_latent_context` と `anchor_latent_fusion` で `context` を得る。
5. `position_scaling_entropy(context)` を復号。
6. 復号済み position scalingを使って `offset_entropy` と `gaussian_scaling_entropy` が平均・Scale Indexを推定。
7. Offset maskを復号、active offsetのみEntropy符号化。Anchor Featureは `feat_context_entropy(context)` でチャネル並列Gaussian。
8. `mlp_opacity`, `mlp_cov`, `mlp_color` へFeature + view(+ optional distance)を入力し、Offsetに対してK個のGaussian属性を生成。
9. `scene.bin` には model weights + coordinate streams + latent/mask/position/offset/scaling/feature streams 等が入る。

## 実装上の確認済みパスと関数

| パス | API / 確認事項 | 研究での使い道 |
|---|---|---|
| `scaffold_codec/config.py` | `anchor_feat_channels=32`, `n_offsets=10`, `anchor_latent_channels=4`, `anchor_context_channels=24` | Config追加 |
| `scaffold_codec/model.py` | `CompressedGaussianModel.__init__`, `anchor_coord_encoder`, `feat_context_entropy`, `offset_entropy` | Attributeモデル実験 |
| `scaffold_codec/model.py` | `construct_anchor_context`, `predict_offset_and_log_gaussian_scaling` | デコーダ因果条件設計 |
| `scaffold_codec/model.py` | `quantize_anchor_latent`, `compute_attr_bits`, `forward` | R–D Loss |
| `scaffold_codec/model.py` | `compress`, `decompress` | Float Codec |
| `scaffold_codec_int/model.py` | `ENTROPY_MODULES`, `RENDER_MODULES`, `compress`, `decode_integer_attributes`, `decompress` | Integer CDF and Stream |
| `scaffold_codec/renderer.py` | `generate_neural_gaussians`, `render`, `prefilter_voxel` | MLP Gauge, Slot-free Decoder |
| `scaffold_codec/train.py` | `main`, `evaluate` | 5点R–D、decode-then-renderの正規評価 |
| `scaffold_codec/entropy.py` | `gaussian_log_prob`, `IndexedGaussianCoder`, CDF16bit等 | 誤差分布、実符号化 |

公式READMEによる整数版トレーニング：

```bash
python -m scaffold.train config/scaffold15k_mipnerf360.yaml data.scene=bicycle data.model_path=outputs/scaffold15k_mipnerf360/bicycle
python -m scaffold_codec_int.train config/codec30k_mipnerf360.yaml data.source_path=datasets/mipnerf360/bicycle data.scaffold_model=outputs/scaffold15k_mipnerf360/bicycle/point_cloud/iteration_15000 data.model_path=outputs/mipnerf360_30k_int/bicycle_lmb0.0006 train.lambda_rate=0.0006
```

### 重要なCode Fact

- `feat_context_entropy(context)` が `2*C_f` 次元（mean/scale index）を返す。**他Featureチャネル間のARは標準ではない**。
- `offset_entropy` は `2*(K*3)` 出力し、Offsetの平均とScale IndexをSlotごとに予測する。
- 標準の `mlp_opacity` 出力は `K`、`mlp_cov` は `7K`、`mlp_color` は `3K`。Output Slotは厳密に対応しており、各AnchorだけでOffsetの順序を入れ替えると不整合になる。
- FeatureのRate推定は独立Gaussian `gaussian_log_prob` に基づく。推定ビットは `scene.bin` のビット数と同じではない。
- Offset Maskは`2^K`通りのCategoricalパターンのCDFを共有する実装（標準 `K=10`で1023境界×2 bytes ≈2046 bytes、実際のside informationの一例）。
- Float CodecではモデルパラメータはFP16で保存される。Integer版では`ENTROPY_MODULES`がQAT整数推論化され、Rendering MLPはFP16で書き込む。
- `coded_model_bits()` は訓練時の近似的なモデルコストを計上するが、最終評価は `len(bitstream)` を優先。

## 公表値（同一原論文 Mip-NeRF360 / 15K+30K）

| lambda_rate | PSNR | MiB | 総復号（秒） |
|---:|---:|---:|---:|
| .0006 | 27.94 | 8.55 | .112 |
| .0010 | 27.86 | 6.56 | .101 |
| .0020 | 27.61 | 4.20 | .081 |
| .0040 | 27.18 | 2.42 | .062 |
| .0080 | 26.54 | 1.32 | .044 |

原論文の平均復号は0.080秒（5動作点の平均）。QAT版の他プラットフォーム横断で45/45のEntropyシンボルとAnchor座標一致が報告されているが、Float Renderingのbitwise一致を意味しない。

ビット配分：Feature+Offset合計は高Rate λ=.0006で77.3%、低Rate λ=.008で53.8%。Anchor Latent 3.4–8.5%。これらは**割合のみ**であり、各案が節約できる量の実測値を示すものではない。

## 最初に保存すべきデータ（診断ログ）

`anchor_feat`, `feat_mean`, `feat_scale_index`, `offset`, `offset_mean`, `offset_scale_index`, `hard_offset_mask`, `anchor_coords`, `anchor_latents`, `log_position_scaling`, `log_gaussian_scaling`, three rendering MLPs' first Linear weights。

**重要**：診断のためにモデル状態を保存する場合、学習済みの元モデルから出力したTensorであり、提案Codecの真のDecoder Side Informationではない。将来のEncoder-only観測をDecoder Contextと勘違いしない。

## 科学的な比較の落とし穴

1. 先に `scaffold_codec` 浮動小数点版で実験してよいが、最終結果には `scaffold_codec_int` を通した実Bitstream復号が必要。
2. Gaussian Metricはレンダリング後に視点で計算される。Feature MSEを改善してもPSNRが上がるとは限らない。
3. 学習Iterationsを揃えてもGPU時間が同じとは限らない。
4. Mip-NeRF360以外の室内・合成・屋外シーンで構造共有の強さが変わる。
5. Point cardinality, fps, parallel decode latency, model-size bytesを同時に監視。
