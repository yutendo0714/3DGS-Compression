# 他タスクのアイデアからどの原理を抽出するか

ここでは有名モジュール名の列挙を避け、**転用する原理**とその成立条件・採用順を整理。

| 元タスク / 理論 | 転用原理 | Orbit | ReCo | Set | 採用・注意点 |
|---|---|---|---|---|---|
| LLM quantization / GaugeQuant | 出力を不変にする基底の自由度を量子化のために使う | ◎ | – | – | COSA MLP first-layerに厳密にFold。量子化前不変性だけでは圧縮利得を主張できない。 |
| Learned image compression | Factorized entropy＋learned analysis transform | ◎ | ○ | ○ | COSA Factorized Gaussianの弱点を明示。SHTCに先行例。 |
| Transform coding / Generalized eigenbasis | Rate allocationとDistortion metricの基底を合わせる | ◎ | – | ○ | `H=JᵀJ`は巨大で近似必須。等方Quantization反例を確認。 |
| Minimum Description Length | 構造を一度送るコストと残差を何度も送るコストの交換 | – | ◎ | ○ | 辞書の成長・廃止を**実bytes**で決める。 |
| Predictive video coding | Base prediction + residual innovations | – | ◎ | ○ | 予測値はDecoder可用、Mode bitsとmotion/poseのside cost計上。 |
| Unbalanced optimal transport | 大きさの違う集合間の部分対応 | – | ◎ | ○ | 学習用Soft matchingをDecoder側に無償で与えない。 |
| Sparse coding / L0 residual | 多数の予測済み要素を明示送信せず、例外だけ送る | – | ◎ | ○ | SupportのIndex cost、Quality-sensitive errorsに注意。 |
| Point cloud compression / OctAttention | 幾何OccupancyとLocal conditional probability | – | ○ | ◎ | `K≤10`ではOctree overheadが高い可能性、必ずDirectとのRD Mode。 |
| Deep Sets | Permutation invariant/equivariantな集合計算 | – | ○ | ◎ | Permutationの概念自体は既知。Slot-free Rendererの性能が差別化要。 |
| Variable-rate neural image codec | 動作点ごとにQuantization/Residual Layerを調整 | ○ | ◎ | ◎ | PCGSなどのProgressive 3DGS圧縮との区別が必要。 |
| Neural geometry / SE(3)-equivariance | 配置が違うだけの構造の再利用 | – | ◎ | ○ | View-dependent appearanceをローカル座標へ戻し、Quaternion/covariance変換を正しく実装。 |
| Mixture-of-experts / RD mode decision | 入力Region/Anchorごとに一番安い符号化方式へ切替 | ○ | ◎ | ◎ | Module数よりSide-information＋Meta-costまで含めて利益があるかで判断。 |

## 4つの別案として残すもの

1. **Model-as-code / Tiny per-scene program**：Gaussian群をMLP Parameter codeで直接生成。SCIONや既存Implicit representationと重複強い。ReCoに吸収。
2. **Diffusion decoder**：超低bitrateのperceptual reconstruction、PSNR/3D multiview consistency/巨大weightsの問題。COSAより優位にするには別の知覚評価を主指標とする必要。
3. **Dynamic Gaussian codebook**：VQの代わりにLattice/Structured Quantizer。SALVQが強い先行、Orbit Q+Δの対照群に採用。
4. **Neighbor attention/Mamba**：より強いspatial contextを作る発想。COSAの高速Decoderの利点を損ねやすく、選定基準の「革新的に保存対象を変える」から外す。

## 評価の順番

**単独のモジュール性能ではなく、最終的にEncoder/Decoderを含む圧縮問題を改善できるか**で評価する。具体的には `actual_bits`, `decoded PSNR`, `GPU time`, `FPS`, `new dependencies/bit-exactness` を同時記録。
