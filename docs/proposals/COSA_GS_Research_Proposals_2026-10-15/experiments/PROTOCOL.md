# 再現・R–D比較・統計・評価プロトコル

## 1. 科学的な同一条件の定義

データ：原論文Mip-NeRF360（9 scenes）、Tanks & Temples（2）、Deep Blending（2）、BungeeNeRF（6）。原論文はimage幅1600を上限とし、Mip/TnT/Deep blendingは**ファイル名順で0番目から8枚ごとTest**、Bungeeは最初31 ViewsをTest。比較対象のコード条件も確認。

基準：COSA-GS `Scaffold15K+RD30K`、5 lambda = `0.0006, 0.001, 0.002, 0.004, 0.008`。新モデルが同じデータセット、同じ初期Scaffold、同じ画像解像度、同じカメラ分割、同じ最適化予算であることを明記。

COSA原論文のMip9平均値：`(λ, PSNR, MiB)`は `(0.0006,27.94,8.55)`, `(0.001,27.86,6.56)`, `(0.002,27.61,4.20)`, `(0.004,27.18,2.42)`, `(0.008,26.54,1.32)`。新研究の実測値ではない。

## 2. Metrics

主指標：**PSNR–actual bytes** および**BD-Rate (PSNR)**。サブ指標：SSIM/LPIPS、Decode time (warmed), Encode time, FPS同解像度/GPU/Renderer、Model bytes, Geometry bytes, Feature bytes, Offset bytes, Latent bytes, Side Info bytes、Visual cropping、per-scene outcomes。

BD-Rateは**共通PSNR範囲**のみ積分する。重なりが極端に狭い場合は数値を出さず、点ごとのSame-PSNR Size比較に切り替える。PSNRが同じSceneごとにサイズを平均してからBD-Rateを出すのではなく、Scene-wise BD-Rateを計算して平均+分散を示す。

**Units**：MB=bytes/1e6, MiB=bytes/2^20、bitsはexact bitstream length×8。Rate proxyは実際のbitsではない。`File root: results/SCENE/SEED/LAMBDA/model.bin`。

## 3. 比較候補

最低：COSA Float/Int、HAC++、COSA same-extra-train、KLT/Δ、kmeans-VQ、Direct Offset、Global slot perm。

Orbit追加：SHTCのTransform concept、SALVQの量子化適応。ReCo追加：SCION（公式報告 + 可能なら同条件再現）、SymGS、CRP-GS。Set追加：小K点群Octree, Morton Delta, Slot-free Generatorのみ。

**禁忌**：SCION等の異なるDataset/training budgetで得た論文数値を表の同一実装評価であるかのように混ぜない。再実装が公開されていなければ「参考比較」と明示する。

## 4. 研究フェーズ

### Pilot 0 — code/logic

- Input：1 scene COSA trained checkpoint、各属性とEncoderが見ているMean/Scale予測をDump。
- Orbit：Feature残差Covariance/Eigendecomposition、Gauged MLP Float identity、FP16 fold difference。
- ReCo：Integer coordinate Block partitionのDeterminism、簡単なCodebook+ResidualのNet Bits（辞書bytes含む）。
- Set：K distribution、Offset residual bitstream、Global permutation invariant test、Toy Shared Head。
- Output：`pilot0.json`, before/after local proxy values; 実性能値とは別。

### Pilot 1 — float codec end-to-end

`bicycle`,`garden`,`drjohnson`の例で2-3 rates。各案最小版について `actual len(bitstream)`, `decoded PSNR`, `encoding time`, `FPS`を保存。New model extra GPU time `ΔGPUh` 明示。別sceneで再現しなければ仮説を弱める。

### Pilot 2 — exact bitstream and performance

QAT/Integer版に移植、3 GPUs（可能であれば）で entropy-decoded symbols equalityをチェック。QP/steps固定で5 rates（設定の制約がある場合少なくとも3）。Float画質の一致ではなくInteger symbolsの一致を指標とする。

### Main — publication

Mip9×5 rates×2 seeds、TnT/DeepBlending×5。重要な比較は同GPUまたは正規化したFPS、Wall-clock training、Mean+standard error（paired per-scene）。推奨予算を大幅に超える場合は少数seedと制約を正直に報告。

## 5. Bit ledger テンプレート

```
scene_id, method, seed, lambda, n_anchor, n_gaussian,
geometry_bits, latent_bits, feature_bits, offset_bits, scale_bits,
mask_bits, cardinality_bits, mode_bits, prototype_bits, index_bits,
pose_bits, style_bits, residual_bits, nn_bits, cdf_bits, header_bits,
ACTUAL_TOTAL_BITS, psnr, ssim, lpips, decode_ms, encode_ms, fps
```

必ず `sum(all disjoint component_bits) == ACTUAL_TOTAL_BITS` をassert。Range coderのshared table/flush bytesを含む**実Stream length**で勘定。`mode` / `dictionary` と元データを二重計上しない。各Streamを明確なBoundaryで区切り、Header fieldsも数える。

## 6. 反証可能な仮説と対照群

### Orbit

Null：同学習・同量子化予算でGaugeは利益なし。`NoGauge+per-channelΔ` + `KLT+refit`がNoGain対照。H1：`LearnedQ+Δ+R`が複数sceneでActual Rateを削減し、DecodeFPSに差が少ない。Optional Rendering sensitivity regularizerは単独アブレーション。

### ReCo

Null：構造共有は既存4ch LatentとConditional Context以上の冗長性を除去できない。`COSA`, `COSA+kmeans`, `prototype-only`, `prototype+conditional residual`, `+hard R–D mode`の順に測る。Net dictionary bitsを含む。`Global/locally repeated`などSceneタイプごとのFailure Caseを報告。

### Set

Null：少数（≤10）の局所PointはGaussian Direct codingが最も効率的。`fixed slot`, `global perm`, `shared head only`, `shared head+direct`, `shared head+Morton`, `shared head+octree`, `+R–D modes`。モデル容量を公平に。`FPS-PSNR-size`の三元トレードオフを必ず示す。

## 7. バグによる見せかけの改善への対策

- Encoder teacher labelsや最新のtarget featureが、Decoderのprobability predictorへ漏れる情報リークを禁止。
- 圧縮前PSNRと復号後PSNRを混ぜない。
- `torch.nn.functional.softplus`等FloatでCoder CDFを再構成するとcross-platform mismatchの可能性。Integer QAT版で最終確認。
- Anchor countが減ったときは、Pruningによる速度改善とCodecによるRate改善を分離。
- Adaptive Gaussian count/Modeが選択されたら、Mode ID/Count/Bounds/Sort tie/Template IDの費用を計上。
- Datasetを変えると複数視点からの最適化解は変わるため、Sceneごとの外挿は慎重に。

## 8. 同予算の定義

同一 `total rendering evaluations` に加え、GPU time (minutes)とPeak VRAMを併記。各案が追加stageを必要とする場合、同じGPU時間COSAを継続学習させる対照群が不可欠。

## 9. 公開時のArtifact

`config_yaml`, git_commit, dependencies lock, feature_dump_metadata.json, all scene.bin files, per_view.csv, rate_breakdown.csv, script to verify decoder symbol equality, GPU/driver info, performance evaluation script, ablations.csv`。論文のSOTA主張は全てこのデータで再計算できるようにする。
