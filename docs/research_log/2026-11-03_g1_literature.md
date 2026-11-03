# 2026-11-03（朝）：G1確定、E004 Stage 1、E009 Stage Bの途中経過、文献の時系列調査

## 要点

- **G1（E002）確定：3案ともno-go**。必須3シーン（playroom・bicycle・garden）と追加2シーン（drjohnson・room）のすべてで上限が5%未満（最大はSetのdrjohnson 3.60%）。3案は「測った仕組み」についてno-goと記録し、中心的な発想はPhase 1R（研究計画 §4b）で再定式化して測る。
- **E004 Stage 1：H2を支持、F2を選択**。復号器と同じ丸めlatentを文脈へ渡すF2は、公式のQATスケジュールのまま2 seedとも崩壊しない（latent 9.3〜9.8%、幾何文脈の最少段数 ≥ 44.8）。同PSNR換算のfloat比はF1 1.037、F2 0.882 → 規則によりF2。崩壊した公式int版より13〜14%小さい（+0.06〜+0.08 dB）。Stage 2（Deep Blending 2シーン × 5点）を投入した。
- **E009 Stage B（未見のrun、γ=0.5固定）**：5本の時点で、3指標とも改善したのは2本（PSNRは3/5、SSIMは4/5、**LPIPSは5/5**で改善）。事前規則（3指標とも ≤ 0 が75%以上）は6本目の結果に関わらず満たせない。正式な判定は手順どおり6本目で記録する。知覚系の指標での改善は未見のrunでも再現している。
- **文献の時系列調査（[docs/literature/2026-11-03_survey.md](../literature/2026-11-03_survey.md)）**：
  - 公表値ではCOSA-GSがPSNR–サイズの最前線（Deep Blending・Tanks&Templesで最小、Mip-NeRF 360はRacerGS・Smol-GSと同等以上）。復号も最速級で、ビット一致の整数版を持つ。**ベースを乗り換える理由はない**。
  - 2026年秋の新着（RacerGS、SCION、CRP-GS、SpeedyGS、Smol-GS、SHTC）は、どれもコードが未公開。
  - Orbit-Aに近い先行研究（SHTC、SALVQ、Observation-Gram、C3DGS）は、どれも「アンカー型の特徴空間へ引き戻した描画感度で、anchorごとに白色化した基底」は扱っていない。ただし、重み付き誤差で最適な変換が白色化空間のKLTであること自体は古典的な結果。
  - COSAのアンカー座標の八分木は文脈なしだが、2値の近傍文脈でも座標streamの4.6〜6.1%（全体の0.4〜0.6%）しか減らない。アンカー型では位置は小さな余地。

## 判断と注意

- 文献の数値はすべて公表値で、本環境では再現していない。HAC系の論文の「MB」はMiBなので、単位をそろえて比べた。
- E009 Stage Bは、結果が数え上げで決まっても、事前の手順どおり6本目で判定を記録する。
- SHTC（学習時の変換符号化）がHAC++比 −10〜−23%を出していることは、Orbitの学習版を考えるときの重要な手がかり。COSAの健全なモデルでは線形の相関（TC）が小さい（E002）ので、同じ大きさが出るとは限らない。

## 実行中

- tmux `baselines`：E001 Phase B（playroom λ=0.001 から）。
- tmux `e004s2`：E004 Stage 2（F2、drjohnson λ=0.004 → playroom・drjohnsonの残り4点）。
- tmux `e009b`・`e009b2`：E009 Stage Bの監視（Phase BとStage 2の各run）。

## 次にやること

- E009 Stage Bの6本目で判定を記録し、何が否定され何が残るかを書く（知覚系の指標での改善をどう扱うか）。
- E004 Stage 2の判定（H3）。ReCoのStage B（高PSNR側）。
- 文献調査は、コードが公開されたら（RacerGS、Smol-GS、SHTC）本環境で同条件の比較をする。
