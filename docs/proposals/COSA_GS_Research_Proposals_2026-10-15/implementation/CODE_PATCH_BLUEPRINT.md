# COSA-GS実装変更ブループリント（適用済みパッチではない）

コード基準：[COSA-GS GitHub](https://github.com/pengpeng-yu/COSA-GS) 2026-10-15。**以下は関数単位の実装仕様であり、元リポジトリに対する完成コードではない。**

## 0. ブランチ分離

```
git clone https://github.com/pengpeng-yu/COSA-GS
cd COSA-GS
git submodule update --init --recursive
git switch -c research/orbit-gs
# branch research/reco-gs and research/setcosa must split from identical baseline commit
```

必ずベースコミットSHA、CUDA/Torch/Driver、カスタム拡張のbuild hashを記録。同じCOSA本体を変更して混ぜない。

## 1. Orbit-GS

### 必須追加モジュール

`scaffold_codec/gauge.py`: `HouseholderGauge(nn.Module)` (`matrix()`, `forward_features(f)`, `fold_renderer(renderer_mlps)`)、`quantize_feature_by_channel`。`Q`は`(C,C)`で `Q@Q.T≈I`。`renderer.weight[:,:C] @ Q.T`。

`scaffold_codec/config.py`:

```yaml
model:
  gauge_enabled: true
  gauge_num_reflections: 8
  feat_channel_steps: true
train:
  gauge_warmup_iterations: 1000
  gauge_freeze_renderer: true
```

### 挿入ポイント

`__init__`: Gauge module / per-channel log scale parameters。`feat_context_entropy`の出力shapeは同じ。`forward`: `anchor_feat`→`y=Q@f` → `μ(c)` / quantize `y` → `renderer` に folded MLP weightsで入力。`coded_model_bits`: Δ vector storage bytesを追加。

`compress`: 変換後Featureを符号化、FoldされたMLP first-layer重みを出力。`decompress`: Feature変数を`y`として復号し、Fold weightのMLPで生成。`Q`を読み込まない。**実ファイルでencoder decoder consistent test**。

*注意*：Generic `Torch.load` checkpointをFold後に再読み込みすると、元Feature `f` の解釈とRendererのGaugeが二重適用され得る。Fold前後のcheckpoint versionを明確に分ける。

## 2. ReCo-GS

新規ファイルの推奨：

- `scaffold_codec/region_partition.py`：`partition(q_anchor_int, block_size)` 決定的なMorton sort。
- `scaffold_codec/prototype.py`：`PrototypePredictor`（region latent dictionary、style、coord embedding、predictor、float/integer可）
- `scaffold_codec/reco_entropy.py`：COSAのconditional mean/scaleにPrototype contextをFusionする。
- `scaffold_codec/reco_stream.py`：dictionary/Region mode/ID/style streamの長さ＋チェックサム＋Decode version。

`load_scaffold_model`: Region indexはAnchor座標を量子化してから構成。RD stepでAnchor Pruneを行うとRegion構成が変わるため、Hard Prune後に再分割、或いはPrune中はPrototypeのRegion Assignmentを再生成。

`compress`: `coord → z → r → dict/modes/styles → μ/σ(feature,offset) → symbols` となるよう整理。`decompress`も同じ依存グラフで、固定小数点モデルの`prototype_predict`を使用。旧COSA `feat_context_entropy(context)`を直接変更するか、既存頭部を残し residual additive correctionsを独立モジュールにする。後者がアブレーションしやすい。

**Code-review blocker**：Region assignmentにTeacher `anchor_feat`や未復号Offsetを使ってはならない。Prototype selectionはEncoderで学習可能だが**選択Indexを必ず符号化**。

## 3. SetCOSA

`scaffold_codec/set_renderer.py`：

```
def generate_set_gaussians(anchor_feat, anchor_pos, view, offset_list,
                           position_scale, gaussian_scale):
    h_anchor = trunk(cat(anchor_feat, view))
    h_point = offset_embed(offset_list)
    attributes = point_head(h_anchor[point_anchor_id] + h_point)
    centers = anchor_pos[point_anchor_id] + exp(r)[point_anchor_id] * offset_list
    return centers, attributes
```

`offset_list`をragged化するには `(flat_offsets[M,3], anchor_ids[M], prefix_offsets[N+1])`を採用。COSA `renderer.generate_neural_gaussians`で `repeat_interleave(K)`していた処理を`prefix_offsets`に合わせて変更。Opacity selectionも各Pointの出力から行い、不要な`mask`が存在しない設計。

`scaffold_codec/set_geometry.py`：`encode_cardinality`, `encode_mode`, `encode_morton_delta`, `encode_occupancy`, `decode_*`。**同一Voxelに複数PointがあるときのMultiplicity**を要する。`K_i`を実際に符号化し、Mode別LengthをHeaderへ。

`training_setup`はVariable cardinalityとGaussian births/deathsを扱う必要がある。最初はTeacherのactive offset数を固定した状態でShared Rendererを蒸留→R–D fine-tuningで変動させる。

## 4. Float / Integer符号化の統一

- **Decoder-available only**：予測に使う `c`, `r`, `m`, `prototype` はそのStreamより前に復号済みであること。
- **Integer deterministic**：全てのEntropy likelihood predictionをQuantization-aware integer opへ落とし込むこと。`torch.sort(float)`など曖昧なTieがある操作をDecoderに置かない。
- **Exact ordering**：Region/order, point tie, NN lookup sorting, bitstream fieldsの順番をversion付きDocumentとして確定。
- **No hidden metadata**：モデル設定が「実験側のconfigから暗黙にわかる」だけなら、公開Bitstreamの独立復号可能性に欠陥がある。Model version and necessary dimsをHeaderに格納、またはStandardized Codec profileとして固定。
- **Atomic failure recovery**：圧縮後`decompress`から再構成し、End-to-end評価前にshape/range/mask count/symbol countを検証。

## 5. 誤差・指標のユニットテスト

1. Gauge Float exact `WQᵀ @ Qf == Wf`（計算誤差許容）；量子化後は一般に差が出る。
2. Codebook Mode M selectionのByte saving > dictionary side costの判定。
3. Permutation equivariance `SharedHead(permuted offsets)==permuted SharedHead(offsets)`。
4. 固定slotのOffsetだけ並べ替えた場合、MLP outputが対応しないことを明示的に検出。
5. `K=0`、同一Leaf複数Gaussian、座標境界、負値、巨大値、Head dtype overflow。
6. 符号化したstreamを完全に再デコードし、`np.array_equal(symbols_encoder,symbols_decoder)`。
7. Benchmarksで `len(scene.bin)`の値を保存。Loss Rateの数値のみで合否判定しない。

## 6. 統合スケジュール

| 段階 | Orbit | ReCo | Set |
|---|---|---|---|
| P0 | QのFloat数式不変性 | 単純Block partition + Offline Prototype | Permutation / frozen Renderer audit |
| P1 | learned Q + Δ のFloat RD | ReCo-A Residual Predictor | Slot-free Head distillation |
| P2 | FP16 folded model | Hard Mode + Dictionary cost | Geometry coding + Mode |
| P3 | QAT integer implementation | QAT int prototype predictor | QAT int set symbols |
| P4 | Multi-rate full benchmark | SCION/HAC/COSA comparison | FPS/size/quality full eval |

**禁止**：各案のP0テストで明確な失敗が出たのに、追加パラメータを大量に使い無理にPSNR改善を狙う。機構の独自利得が見えない段階では次段へ進まない。
