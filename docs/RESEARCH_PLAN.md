# 研究計画：COSA-GSを基盤とした3DGS圧縮の新手法検証

最終更新：2026-11-03 / 状態：Phase 0（ベースライン再現）・Phase 0.5（Pilot 0、int版の崩壊の監査）実行中

入力資料（これ以外の外部プロジェクトの知見は用いない）：
- 研究動向：[3dgs_compression_literature_review.md](3dgs_compression_literature_review.md)（2026-10-21時点、約170本）
- 時系列の技術調査と実装調査：[literature/2026-11-03_survey.md](literature/2026-11-03_survey.md)（アンカー型の系譜、公表値のCOSA基準比較、GitHub実装、本研究への示唆）
- 提案パッケージ：[proposals/COSA_GS_Research_Proposals_2026-10-15/](proposals/COSA_GS_Research_Proposals_2026-10-15/)（読み取り専用。Orbit-GS / ReCo-GS / SetCOSA の3案）
- 一次資料：COSA-GS論文（arXiv 2609.30245）と公式実装（commit `d81f98a`）

## 1. 目的と成功の定義

COSA-GS（arXiv 2609.30245、公式実装 commit `d81f98a`）を基盤に、提案3案の仮説を**実bitstream（`len(scene.bin)`）でのR–D改善**という基準で検証し、生き残った1案へ資源を集中する。

- **主指標**：PSNR（8bit量子化した描画、COSAの`evaluate`と同一）対 実バイト数、シーン別BD-rate（共通PSNR区間のみ積分）の平均±分散。
- **成功**：COSA公式（int版）と、同じ追加学習予算を与えたCOSA（extra-steps）の両方に対し、複数シーン・複数レートでPareto改善。復号時間・FPSの悪化は併記。
- **撤退**：各案の`experiments/DECISION_GATES.md`のゲートに従う。予め決めた閾値を結果を見た後で動かさない。

## 2. コード監査で確認した基準仕様（提案資料の記述を実コードで検証）

| 項目 | 実装上の事実（`third_party/COSA-GS`） | 研究上の意味 |
|---|---|---|
| 量子化ステップ | 属性ごとに**スカラー1個**（`log_{feat,offset,position_scaling,gaussian_scaling,anchor_latent}_coding_scale`）。特徴32chは共通ステップ | Orbitの「per-channel Δ」はCOSAに無い自由度。ただし対角ゲージ（チャネル拡縮をMLP第1層へfold）でも同じ効果が0 byteで得られる点に注意 |
| 確率モデル | 文脈からmean＋scale index（128段、0.1〜256の対数格子）を予測する因子化離散Gaussian。特徴チャネル間の自己回帰なし | Orbitの回転の利得源は因子化ギャップ（TC）のみ |
| 文脈 | 量子化座標→`anchor_coord_encoder`、4chのanchor latentを段階的ARで符号化し融合 | ReCoのPrototypeはこの24ch文脈と競合 |
| Offset | slotごと（K=10）の平均・scaleを予測、active slotのみ符号化。mask は 2^K パターンの共有CDF（1023境界×2B=2046B） | SetCOSAの対象。slot固定の出力ヘッドとslot順は1対1対応 |
| 重み | float版：符号化対象パラメータを全てFP16。int版：エントロピー網をint8 QAT（重み・活性8bit、int32累積、固定小数点20bit）、描画MLPはFP16 | Orbitのfold後重みはFP16丸めを受ける |
| 学習 | Scaffold-GS 15K → RD 30K（Mip360）。mask確定25K、QAT observer凍結25K、5K毎にcompress→decompress→評価 | 全手法で同一のScaffold初期値（E000）を共有 |

**理論上の注意（Orbit）**：特徴`f`と描画MLP第1層`W`がともに自由パラメータなので、可逆変換`T`によるゲージ（`f→Tf`, `W→WT⁻¹`）は関数クラスを変えない（提案資料 ORBIT_GS §1の通り）。COSAの学習代理損失（一様ノイズ＋連続Gaussian密度）はノイズの2次モーメントが回転不変なので、回転方向にはほぼ平坦である。したがってOrbitの利得は (a) 実符号器（丸め・離散化・scale indexの丸め・FP16重み）と代理損失のずれ、(b) 因子化確率モデルが捉えない相関、(c) 最適化経路の違い、からしか生じない。Pilot 0では (b) と per-channel配分の不均衡を測る。

## 3. 3案の位置付け（実験前の評価）

| 案 | 狙う冗長性 | 利得の上限を決める量（Pilot 0で測る） | 主なリスク・新規性境界 |
|---|---|---|---|
| **Orbit-GS** | 量子化座標の選択（回転＋チャネル別ステップ） | 条件付き残差のTC（回転）、チャネル別歪み寄与の算術/幾何平均比（ステップ配分） | 関数クラス不変のため代理損失上の利得は無い（§2）。GaugeQuant、SHTC、SALVQ、RacerGS（NeurIPS 2026、特徴グループ間の自己回帰でチャネル相関を直接モデル化）と衝突 |
| **ReCo-GS** | シーン内の反復構造 | Encoder-only oracle（最良プロトタイプ）による残差エントロピー削減 − index・辞書コスト | SCION（NeurIPS 2026）と衝突。自然シーンで反復が乏しい。4ch latentと重複 |
| **SetCOSA** | slotラベル（順序）と固定Kの冗長性 | mask stream実長、H(pattern)−H(K)、offset bitsに対するlog2(K!)上界、slot役割の偏り | slot固有ヘッドの表現力喪失、Octree overhead（K≤10）、FPS低下 |

初期優先度は決めない。Pilot 0の上限診断で、上限自体が全体の5%未満の案は早期に棄却する（ゲートG1、[E002](experiments/E002_pilot0_headroom.md)）。

## 4. フェーズと現在地

| Phase | 内容 | 実験ID | 状態 |
|---|---|---|---|
| 0 | 環境構築、Scaffold-GS 15K（全13シーン）、COSA-GS int版 5レート×13シーン | E000, E001 | **実行中** |
| 0.5 | Pilot 0診断：各案の利得上限（実bitstream ledger＋確率モデル＋描画感度） | E002 | 完了：G1で3案ともno-go（5シーン）。付随して学習後のステップ調整の余地も否定（E005）。G1後はPhase 1R（§4b） |
| 0.5b | ベースライン監査：int版（QAT）のanchor latent崩壊の機構と対策 | E003, E004 | E003完了（H1支持：QAT開始5Kで崩壊せずfloatと同等。公式int設定は全runが学習初期に一時崩壊し、回復の時期で最終RDが変わる）。E004：Stage 2でH3支持（F2は公式int比 BD-rate −19.6%、deep_blending 2シーン）、Stage 3（Mip-NeRF 360）は3案を優先するため一時停止 |
| 1 | G1を通過した案のfloat版最小実装：1 scene × 2 rates、COSA extra-steps対照 | E1xx | 未着手 |
| 2 | int版移植、2 scenes × 3 rates、entropy復号シンボルのビット一致検査 | E2xx | 未着手 |
| 3 | 全9+2+2シーン × 5レート × 2 seeds、BD-rate、復号時間（単独GPUで再計測） | E3xx | 未着手 |

ゲートの判定規則は提案資料 [`experiments/DECISION_GATES.md`](proposals/COSA_GS_Research_Proposals_2026-10-15/experiments/DECISION_GATES.md) を採用し、暫定Go基準「同PSNRで実全体レート −5% 以上」を変更しない。

## 4b. Phase 1R：3案の再定式化（2026-11-03、G1の最終判定の前に追記）

G1（E002）は提案の**測った仕組み**についての判定で、記録はそのまま残す。そのうえで、3案の中心的な発想のうちG1で測っていない部分を、学習を伴わないプローブで1つずつ測る。各プローブは実行前に実験ノートへ目的・仮説・判定基準を書く。

| 案 | 否定された仕組み（G1・E002追加分析・E005） | まだ測っていない部分 | 手がかり | プローブ |
|---|---|---|---|---|
| Orbit | 全体回転による相関除去（TC 0.5〜0.8%）、対角のチャネル別ステップ（実測で利得なし）、学習後の属性別ステップ（E005） | 描画感度に合わせた回転と方向別ステップの**同時**選択（提案の中心命題「量子化・描画感度・確率モデル制約下の座標選択」） | 集約した描画感度行列 Σ JᵀJ の固有値の広がりは11〜14で、対角成分の広がり（2.6〜6）より大きい。回転すると因子化モデルでの符号化コスト（チャネルの混合）が増えるので、正味は未知 | [E006](experiments/E006_orbit_sensitivity_rotation.md) |
| ReCo | 特徴への平均シフト型prototype（中レート） | (a) 提案が主張する高PSNR側（λ=0.001）、(b) offset・Gaussスケールへのprototype、(c) latent自体の近傍間共有（latentは全体の4〜10%で、他の案が狙った冗長性を吸収していた部分） | 崩壊したモデルでは上限が大きかった（latentが無いと冗長性が残る） | 高レート点のPilot 0（E004 Stage 2の健全な曲線で）、latentの空間予測、offset・スケールのoracle |
| Set | slotラベル・順序情報の除去だけ（上限1.5〜3.7%、3案で最大） | DECISION_GATESのG1の後半「Direct以外のgeometry codingが効くか」：同じanchor内の複数offsetの相関（offsetは全体の20〜30%） | 未測定 | anchor内で先に復号したoffsetから次を予測したときの条件付きエントロピー |

進め方：
- 順番は E006（Orbit）→ Setのoffsetプローブ → ReCoのlatent・offsetプローブ → 高レート点のPilot 0（曲線が揃い次第）。
- 結果（2026-11-03 01:47）：E006（Orbit、全anchor共通の基底）H6不成立。drjohnsonだけ3指標で小幅改善（−1.7%）。障害は回転後の残差を因子化モデルで符号化するコスト。E007（Set、anchor内のoffset相関）H7不成立（正味 ≤ 0.21%）。E008（ReCo、latent・offset・スケールのprototype）H8不成立（どのstreamでも正味が負、latentの空間文脈だけ +0.3%まで）。
- 次の一手：[E009](experiments/E009_orbit_adaptive_basis.md)（Orbit-A、anchorごとの感度白色化基底）。E006の障害（混合コスト）を構成上0にする。高レート理論の利得は4 runで4.3〜4.7%。
- 結果（2026-11-03 09:57）：E009はH9（Stage A、1/4）・H9B（未見の6本、3指標とも改善は33%）とも不成立。ただしLPIPSは10/10、SSIMは9/10のrunで改善（1〜2%）、PSNRは6/9で一貫しない。学習なしのOrbit-Aは、主指標で一般的な改善を示さない。
- 結果（2026-11-06 11:52）：学習なしの測定をさらに3つ行った。近傍anchorの幾何による文脈・座標系（探索、全体の0.2〜0.3%）、E010（3案の上限を5点の曲線すべてで）。どの案も、どのレートでも半数以上のシーンで5%に届かない。最大は低レートのSet（deep_blendingのλ=0.016で6.3%・6.1%）。学習済みのCOSAに後から加えられる符号化の工夫は小さい、という結論はレートを変えても同じ。
- 方針（2026-11-06）：3案を**学習の中に入れる**段階へ進む（提案書の中心命題はどれも学習時の表現・座標の選択）。第一弾は[E011](experiments/E011_orbit_training.md)（Orbit-T：学習する直交Q＋チャネル別ステップ、提案書の最初のGo/No-Go）。規則上はH11成立・H11-Q不成立だが、効果がseedのばらつきと同程度だったため、3 seedの追試[E012](experiments/E012_orbit_training_replicates.md)を実行中。次はSetの学習版（slot無しrenderer＋決まった順序でslotを詰め直す。低レート側が主な対象）。
- 結果（2026-11-08 04:55）：[E012](experiments/E012_orbit_training_replicates.md)で**H12成立**。Orbit-T（学習する直交ゲージ＋チャネル別ステップ、描画MLPへ畳み込み、追加伝送なし）は、playroomの3 seed平均で公式floatに対しBD-rate PSNR −14.1%、SSIM −11.6%、LPIPS −8.1%。同じλでは、1〜3%小さく、かつ0.03〜0.09 dB良い。3案で初めて、学習版が事前規則の基準を通った。G3（[E013](experiments/E013_orbit_g3.md)、3シーン×3レート、回転の寄与も分ける）を実行中。
- 2026-11-08 05:25：Setの学習版[E014](experiments/E014_set_training.md)を投入した。slot無しのrendererと、決まった順序でのslotの詰め直しの2つを入れる。学習済みのslot MLPからの蒸留では、学習開始時に14 dB届かず、提案書のA1（特徴を固定したままでの描画パリティ）は成り立たなかった。そのため、Scaffold-GSの15Kの段からslot無しで学習する。
- 2026-11-09 02:31：E014の途中（9/12）の記述。Setの符号化側は見積もりどおり効いた（詰め直しでmaskのstreamが約65%減、全体の3.7〜5.6%）。画質の不足はrenderer側で、slot無しのScaffold-GS 15Kでは21%のanchorで10個のoffsetが1点に潰れていた（公式0%）。Scaffold-GSのoffsetの0初期化と、slotで共有するヘッドの組み合わせで対称性が崩れない、という仮説を[E015](experiments/E015_set_uniform_init.md)（offsetの初期値をU[−1/2, 1/2]³に）で検証する。
- 結果（2026-11-09 07:21）：[E014](experiments/E014_set_training.md)は**H14不成立（この形のSet-Tはno-go）**。S2 vs 公式floatのBD-rate PSNR +22.3%。分解では、符号化側は事前の見積もりどおり（詰め直しでmaskのstreamが約65%減、全体の3.5〜5.4%）。負けた原因は、slot無しのrendererが同じλで0.44〜0.63 dB低いこと。外れ値の1本（28.32 dB）は、復号器の出力と学習済みの状態の照合（`gsclab.analysis.decode_check`）でコーデックの不具合ではないと確かめた。E015（段階A）を実行中。
- 2026-11-09 08:06：ReCoの学習版[E016](experiments/E016_reco_training.md)（ReCo-T）を事前登録した。復号器が座標から決められる領域コードを、COSAの文脈に加える（提案書ReCo-Aの領域コードa_jと共有の予測器G。離散の辞書はこれが効いてから）。学習なしの測定（prototypeの平均シフト・混合分布・2パス空間文脈）はどれも上限が小さい。しかし、それらは学習済みの表現を固定したときの上限で、COSAの論文も「最適化がanchor間の依存を減らす」を検証していない。これを学習の中で反実仮想として試す。
- 結果（2026-11-09 11:40）：[E015](experiments/E015_set_uniform_init.md)は**G15a不成立**（29.586 dB）。offsetのuniform初期化で潰れたanchorは0.0%になったが、画質は0初期化より0.55 dB低い。潰れは画質の不足の原因ではなかった。残る差はanchorの数（slot無しで学習したScaffold-GSは97K・107K、公式222K）。次は[E017](experiments/E017_set_swap.md)：公式のScaffold-GS 15K（anchorは公式と同じ）から出発し、コーデックの段でrendererを差し替える（蒸留で初期化）。E016の後に自動で始まる。
- 結果（2026-11-10 01:41）：[E016](experiments/E016_reco_training.md)は**H16不成立・小さい改善**。R1 vs O0のBD-rateはPSNR −6.6%（95パーセンタイル +1.5%）、SSIM −13.1%・LPIPS −9.0%（区間が0未満）。領域コードは学習で使われたが、主にlatentの情報を置き換えた（latent＋特徴が全体の2.2〜3.5%減り、コードが1.3〜2.9%増えた）。事前規則どおり、Orbit-Tとの組み合わせ[E018](experiments/E018_orbit_reco.md)を事前登録して3本目の枠で始めた（OR vs O3で、ReCo-Tの上乗せを判定）。E017は、公式の222K anchorsでslot無しのヘッドのメモリが約6 GBになり、E013の2本と同時に載らなかったため止めた。ヘッドの活性を逆伝播で計算し直すようにして、E018の後に回す。
- 2026-11-10 04:00：Orbit-Tの得の仕組みを、学習済みのcheckpointで調べた（[2026-11-10_orbit_mechanism.md](research_log/2026-11-10_orbit_mechanism.md)、学習なし、判定に使わない）。学習した回転は、文脈の残差のエネルギーを少数の座標に集める（上位4軸の分散が51〜62%、公式18〜35%）。チャネル別のステップは分散に沿って割り当てられる（Spearman +0.77〜+0.95）。特徴のビットの90%は、32座標のうち10〜22座標が運ぶ。ステップだけ（O1）では、エネルギーは集まらない。特徴のビット数そのものはあまり減らず、得は同じビットでの画質とlatentの減少から来る。学習済みの残差の相関は、この学習の中での得を予測しない（01:49の結論を訂正）。整数版のOrbit-Tの試運転も通った（Phase 2の準備）。
- 結果（2026-11-14 08:02）：[E013](experiments/E013_orbit_g3.md)で**H13・H13-Qとも成立**。Orbit-Tは3シーンで公式floatに対しPSNR BD −15.9%（drjohnson）・−8.4%（room）・−5.9%（garden）、回転そのものの寄与も3シーン平均−2.3%。[E018](experiments/E018_orbit_reco.md)は**H18不成立**（ReCo-Tの得はOrbit-Tと重なる、OR vs O3でPSNR +5.9%）。[E017](experiments/E017_set_swap.md)は**G17a不成立**（slot無しのrendererで0.67 dB低い）。次：Phase 2の[E019](experiments/E019_orbit_int.md)（整数版、F2の上）と、固定KLTの対照[E020](experiments/E020_orbit_klt.md)を事前登録して始めた。ReCoはOrbit-Tが触らないstream、Setは公式のrendererのままslotの識別を安く送る形を、それぞれ設計する（[2026-11-14_orbit_generality.md](research_log/2026-11-14_orbit_generality.md)）。
- 結果（2026-11-17 03:15）：[E020](experiments/E020_orbit_klt.md)は**H20不成立**（O3 vs OK：PSNR +0.4%、SSIM −3.8%、LPIPS −3.5%）。固定したKLTの座標でステップを学ぶだけで、roomのPSNRの得が全部出る（OK vs O0 −9.0%）。主張は「公式の容器に畳み込める、学習するステップとエネルギーを集める座標」へ。[E019](experiments/E019_orbit_int.md)は**H19不成立**（整数版：room −7.6%・playroom +1.5%）。整数版でも回転・ステップ・同じλのサイズ削減はfloat版と同じで、playroomの差はPSNRのseedの揺れの中。Phase 3（全シーン、整数版）は始めず、Orbitの形を[E021](experiments/E021_orbit_gl.md)（一般の線形ゲージOL、KLTから始める回転OKR）で決めてから、評価を設計する。公式int版のベースライン（E000・E001）は全13シーン×5点が揃った（[2026-11-17_orbit_verdicts.md](research_log/2026-11-17_orbit_verdicts.md)）。
- 2026-11-17 04:05：ReCoの次の形ReCo-S（anchorごとの量子化ステップを復号済みの文脈から予測、Orbit-Tの上）を[E022](experiments/E022_reco_steps.md)で事前登録した。E021の各キューの後に、同じ枠で自動で始まる。
- 結果（2026-11-17 15:43）：[E021](experiments/E021_orbit_gl.md)は**H21-L・H21-Kとも不成立**（OL vs O3：PSNR +1.4%、SSIM +0.5%、LPIPS +0.1%。OKR vs OK：PSNR +0.1%、SSIM −3.8%、LPIPS −3.5%）。一般の線形ゲージ（OL）も、KLTから始める回転（OKR）も、O3と同じλでサイズ±0.9%・PSNR 0.06 dB以内の同じ点に着き、どれも学習後の特徴のKLTには行かない。線形ゲージの族はOrbit-Tで飽和しているので、O3を方法のまま残す。次は事前規則どおり、O3をより多くのシーンで評価する設計（E023）。方法の系にReCo-Sを含めるかは、2026-11-17 15:29に始まった[E022](experiments/E022_reco_steps.md)の判定で決める（[2026-11-17_orbit_gauge_family.md](research_log/2026-11-17_orbit_gauge_family.md)）。
- 2026-11-17 16:08：[E023](experiments/E023_orbit_heldout.md)を事前登録して投入した。O3を、開発に使っていない9シーン（mipnerf360のbicycle・bonsai・counter・flowers・kitchen・stump・treehill、tandtのtrain・truck）で、公式floatと比べる（3レート、seed 0、54 run）。判定はデータセットごとの平均曲線のBD-rateで、Go基準（−5%）を使う。大きなシーンは1本で11〜15 GBを使うので、見積もったピークを予約して詰めるプール（`gsclab.pool`）で回す。整数版の全シーンでの評価（Phase 3）は、E023の後に設計する。
- 結果（2026-11-17 20:15）：ReCoのステップの余地を、学習なしで3段階に測った（roomのO3の6 run）。[E024](experiments/E024_reco_oracle.md)（高レートの近似の理想）は**H24-0**（+1.87%）、[E025](experiments/E025_reco_lagrangian.md)（Lagrangeの理想）は**H25-A**（+5.33%、ただし約半分は丸めの運）、[E026](experiments/E026_reco_sources.md)（復号器が実現できる分）は**H26-0**（Δ = +1.93%：復号器の情報からの予測で+2.68%、streamの釣り合いだけで+0.75%）。ReCoのステップの方向を閉じる。ReCo-Sが散らばりを学べなかった（E022の途中経過）のは主に学習の問題だが、取れる上限が約2%と小さい。これまでに測ったReCoの冗長性はどれも2%に届かないので、次のReCoの形は、E023の他のシーンで同じ調査を回すまで保留する（[2026-11-17_reco_step_headroom.md](research_log/2026-11-17_reco_step_headroom.md)）。
- 結果（2026-11-17 21:58）：Orbitの次の形として、回転した座標でのチャネルの組の自己回帰の余地を、学習なしで測った（roomのO3の6 run）。[E027](experiments/E027_orbit_ar.md)は**H27不成立**（−0.51%、学び方の目的が評価とずれていた）、[E028](experiments/E028_orbit_ar_hard.md)は目的を直しても**H28不成立**（−0.11%、取り置いた半分の節約は特徴の最大1.1%、重みの費用を引くとほぼ0）。COSAのlatentがanchorの中の依存を先に取っていると考えられる。Orbitの形の探索は閉じ、O3を方法のままE023とPhase 3に進む（[2026-11-17_orbit_ar_headroom.md](research_log/2026-11-17_orbit_ar_headroom.md)）。
- 結果（2026-11-18 06:25）：[E022](experiments/E022_reco_steps.md)（ReCo-S、roomの12 run）は**H22-S・H22-Fとも不成立**（RS vs O3：PSNR +14.2%、RSF vs O3：+13.8%。どちらもSSIM・LPIPSの区間が0より上）。頭はanchorごとの散らばりをほとんど学ばず（ln gの標準偏差は最大0.23、半数のrunで範囲の端）、対象のstreamのバイトはほぼ変わらなかった。損の大部分は、全12 runでlatentから特徴へビットが移ったことから来る（頭のレートの勾配が文脈を通ってlatentを弱めたと考えられる）。事前の分岐の次の形（領域コード）は、E026のH26-0ですでに閉じたので設計しない。E023にはReCo-Sの系を足さず、E023は2026-11-18 06:02にE022の空いた枠から始まった（[2026-11-18_reco_s_verdict.md](research_log/2026-11-18_reco_s_verdict.md)）。
- 2026-11-18 06:40：[E029](experiments/E029_reco_heldout.md)を事前登録した。E026の調査（復号器が実現できるanchorごとのステップの割り当て）を、E023のO3の27 run（開発に使っていない9シーン）で回す。データセットの平均でΔ ≥ 2%なら、E022の失敗を直した形（ReCo-S2）の学習を設計する。11:45の最初のrun（counter）で再現の確認が通らなかった。調査のビットの数え方（厳密なガウス）が、裾の記号を符号器より大きく数えていたため。符号器自身の表とエスケープのコストで数えるよう直した（12:01、判定基準は同じ）。roomの6 runでは、どちらの数え方でもE026の値は0.05ポイント以内で同じ（[2026-11-18_coder_rate.md](research_log/2026-11-18_coder_rate.md)）。
- 2026-11-18 12:29：Setの次の形として、[E030](experiments/E030_set_rank.md)（Set-R）を事前登録した。描画MLPの行ごとの出力は残し、行をanchorの中でのoffsetの順位に対応させる（順位は復号したoffsetだけから決まる）。maskを描画MLPの不透明度から予測する形は、11/14の探索でmaskの0.9%しか減らさなかったので、残る候補はこの形だけである。段階AはScaffold-GSの段の画質の関門（G30a、playroom、公式−0.10 dB）で、E023の横で回す。成立すれば、段階B（COSAの段：残ったoffsetの中での順位、maskを個数だけで送る、offsetを順位の順で送る）を別のノートで設計する。
- 結果（2026-11-18 15:52）：[E030](experiments/E030_set_rank.md)は**G30a成立**（順位のラベルのScaffold-GS 15K：30.977 dB、関門30.944、公式31.044）。offsetの89.1%で順位がslotの番号と違い、ラベルは実際に働いた。slotの番号を使わない共有のヘッド（E014・E015・E017）の損0.4〜0.7 dBは、行ごとの重みを捨てたことから来ていたと考えられる。次は段階B（COSAの段、E031）を設計する（[2026-11-18_set_rank_gate.md](research_log/2026-11-18_set_rank_gate.md)）。
- 2026-11-18 16:10：[E031](experiments/E031_set_rank_codec.md)（Set-Rの段階B）を事前登録した。Orbit-T（O3）の上で、描画の行を有効なoffsetの順位で割り当て、有効なslotを順位の順に先頭へ詰める。公式の符号器のままでmaskの費用がH(K)になる（試運転で2.85 bits/anchor、H(K)は2.82）。まずroomの順位のScaffold-GS 15Kで関門G31aを確かめ、通ればroomの6 runをO3（E013）と比べる（H31：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0、E022と同じ形）。
- 結果（2026-11-18 16:48）：[E031](experiments/E031_set_rank_codec.md)は**G31a不成立**（roomの順位のScaffold-GS 15K：31.194 dB、関門31.304、公式31.404）で、段階Bは回さない。公式はoffsetの約半分を0のまま休ませる（room 55.2%、playroom 50.0%）が、順位のラベルでは休ませられない（1.8%、0.8%）。slotの番号は、描画の行のラベルであると同時に、anchorごとに使う数を変える休みの印でもあった。次のSetの候補（Scaffold-GSの段から生きているかを学ぶmask）は、上限が小さいので、OrbitとReCoの判断の後に回す（[2026-11-18_set_rank_room.md](research_log/2026-11-18_set_rank_room.md)）。
- 結果（2026-11-22 06:39）：[E023](experiments/E023_orbit_heldout.md)は**H23-M・H23-Tとも不成立**（O3 vs O0の平均曲線のPSNR BD：mipnerf360 −0.06%、tandt +1.54%。SSIM・LPIPSは両方で約3%良い）。開発に使っていないシーンでのOrbit-Tの得は、同じ画質で約2%小さいだけで、節約は主にlatentから来る。開発に使ったシーンの大きな得は、シーンを選んだ結果を含んでいた。事前の分岐どおり、Phase 3には進まない。[E029](experiments/E029_reco_heldout.md)は**H29-M成立**（mipnerf360：Δ = +4.12%、runごとの中央値+2.59%）・**H29-T不成立**（tandt：−0.64%）で、ReCo-S2（領域コードの形、B = 128）をmipnerf360の開発に使っていないシーンで設計する（[2026-11-22_heldout_verdicts.md](research_log/2026-11-22_heldout_verdicts.md)）。
- 2026-11-22 06:55：E029の分岐どおり、[E032](experiments/E032_reco_regions.md)（ReCo-S2の領域コードの形）を事前登録した。Orbit-T（O3）の上で、B = 128のブロックごとに送る符号でanchorのステップを変える。E022の失敗の2つの原因（ステップの水準のずれ、頭の勾配による文脈とlatentの弱まり）は、streamごとに平均0にすることと、符号を読むネットワークを置かないことで除いた。mipnerf360の開発に使っていない7シーン × 3レートの21 runで、E023のO3とデータセットの平均曲線で比べる（H32：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0）。
- 学習を伴うPilotへ進むかのふるい分け：学習なしの実測で同PSNRの全体レート −2%以上（SSIM・LPIPSで悪化しないこと）、または上限で5%以上。対象streamが重ならない再定式化どうしは組み合わせて評価してよい（各成分 ≥ 1%）。
- 最終的な主張の基準（同PSNRで実全体レート −5%、COSA公式とextra-steps対照の両方に対して）は変えない。シーン限定の改善はシーン限定として報告する（DECISION_GATES G3）。

## 5. ベースライン再現の基準（E001）

- 公式int版 `scaffold_codec_int.train`、設定は公式`config/codec30k_*.yaml`のまま（変更はデータ/出力パスとλのみ）。
- 比較値：COSA論文のシーン別表（本プロジェクトでarXiv原典から抽出、`configs/reference/cosa_paper_results.json`、抽出手順は同ファイルの`source`欄）。シーン平均でPSNR ±0.1 dB・サイズ ±5% 程度を「再現」の目安とする（目安であり、外れた場合は原因を調べて記録する）。
- 計時（train/encode/decode秒）はキュー実行中の値であり、論文比較用の復号時間はPhase 3で単独実行して再計測する。

## 6. 評価・記録の規約（全実験共通）

- バイト数は`scene.bin`の実長。`gsclab.bitstream.ledger`で全バイトを成分に割り当て、合計が実長と一致することをassert（提案資料PROTOCOL §5のbit ledger）。
- `MB = 10^6 bytes`、`MiB = 2^20 bytes`を区別。
- 圧縮前PSNRと復号後PSNRを混同しない（COSAの`evaluate`は常に復号後モデルで描画）。
- Encoder-only情報（教師特徴、未復号値）を確率予測へ流さない。Decoderが持たない情報はside infoとして課金。
- 全runはW&B（project `3dgs-compression-cosa`、group=実験ID）と`docs/experiments/runs.jsonl`に記録し、実験ノート（`docs/experiments/E*.md`）からリンクする。

## 7. 新テーマ：典型構造の辞書でコンテクストモデルを豊かにする（2026-11-22〜）

- 発端（ユーザーの指示、2026-11-22）：Learned Image CompressionのDCAE（Lu et al., CVPR 2025）のように、典型構造の辞書をあらかじめ符号器と復号器に持たせ、コンテクストモデルを豊かにする考えを、3DGSの圧縮で効くようにする。単純な移植で駄目でも、特徴の変換で辞書とコンテクストモデルを共通の特徴に落とし込むなど、多くの形を、仮説と検証を繰り返して一つずつ確かめる。早い段階で可能性を潰さない。
- 文献（[2026-11-22_dictionary_priors.md](literature/2026-11-22_dictionary_priors.md)）：
  - DCAE：全画像で共有する学習済みの辞書（128 × 640、送らない）に、ハイパープライアと復号済みのスライスからの問い合わせでcross-attentionをかけ、平均・スケールの予測に足す。辞書の分でBD-rate約3.1ポイント。
  - HiDE：粗い辞書と細かい辞書の2段で、DCAEの「少数の項目ばかり使われる」偏りを直し、1.35ポイント。
  - HEMGS（3DGS）：学習済みのPointNet++を、シーンに依存しない事前分布として確率モデルに入れる。ただし事前学習そのものの効果は分けられていない。
- 3DGSでの違い：COSAの確率モデルはシーンごとに学習され、ファイルで送られる（低レートではファイルの5〜7%）。シーンをまたいで学んだ辞書なら送らずに済むが、特徴はシーンごとに座標が違う（描画MLPもシーンごと）ので、そのままでは比べられない。
- 学習なしの調査の限界：学習済みの属性を後から測る調査は、学習の中で分布が作り直される分を見ない（Orbit-Tの得はそこから来た、2026-11-10の訂正）。辞書の形は、最後は辞書を入れて学習するrunで確かめる。
- 最初の探索（2026-11-22、結果には使わない）：anchorの座標（ファイルの8〜16%）。COSAの八分木は文脈を使わない。roomのλ0.002では、細かい3段（ビットの大部分）の占有は、同じ段の26近傍と、先に復号した近傍の子の位置を文脈にしても、ほとんど減らない（1ノードあたり2.41→2.40、2.89→2.84、3.18→3.09 bit）。粗い段は6〜10%減るが、ファイル全体では約0.5%。anchorの細かい位置は、まわりから予測できない。幾何は、辞書の効く場所ではない。
- 形の候補（順に確かめる）：
  1. **そのままの移植**：COSAの融合した文脈（24 ch）の後に、DCAEの辞書とcross-attentionのブロックを入れ、すべての属性の確率モデルに渡す。辞書はシーンごとに学習して送る（小さい）。
  2. **シーンをまたいで学んだ辞書**：辞書を多くのシーンで学んで固定し、送らない。問い合わせとキーの射影はシーンごとに学ぶ（シーンの特徴を、辞書のある共通の空間に写す変換）。
  3. **共通の特徴空間**：描画MLPや特徴の確率モデルをシーンをまたいで共有し、特徴を比べられるようにしたうえで、特徴の典型構造の辞書を持たせる。ネットワークを送らなくて済む分（低レートで5〜7%）も得になる。
  4. 近傍の集約を問い合わせに入れる（DCAEの多重スケールの特徴の集約にあたる）、HiDEの2段の辞書、辞書の項目の使われ方の偏りを防ぐ工夫。
- 共通の空間についての整理（2026-11-22 11:35、ユーザーの問い「共通の空間に写す変換が肝か」への答えを具体化）：
  - COSAでは、文脈cから先（すべての属性の確率モデル）と、特徴から先（描画MLP）が、すべてシーンごとに学ばれる。共有の部品の出力をシーンごとの部品が読む限り、共有の部品には共通の意味がない（シーンごとの部品がどんな出力にも合わせてしまう）。共有の辞書が意味を持つのは、その出力を「意味が全シーンで同じもの」が受け取るときだけ。
  - その候補は3つある。(i) 物理量のstream（offset・Gaussのスケール・position scaling・mask、ファイルの約35%）。値の意味はもともと全シーンで同じ（位置・大きさ。回転は局所の座標系で揃う）。(ii) 標準化したシンボルの空間（スケールの段のもとでのシンボル。COSAが唯一シーンをまたいで共有している空間）→ E036。(iii) 特徴。ただし描画MLPを全シーンで共有したときだけ → E035。
- 2026-11-22の時点の進め方（3本の筋。どれも捨てずに進める）：
  - **筋A（シーンごと、問い合わせを豊かにする）**：E033（形1）と、E034（学習なしの余地の地図）。E034の最初のrun（counter λ0.002）では、特徴のチャネルの自己回帰が最も大きく（ファイルの約0.8%）、辞書のブロックは同じ大きさのMLPのブロックより小さかった。DCAEの問い合わせ（ハイパープライア＋復号済みのスライス）に合わせて、チャネルの自己回帰を問い合わせに入れる形を、E034の9 runの後に学習で試す。
  - **筋B（シーンをまたぐ、共通の特徴空間）**：E035（共有の描画MLPの関門）→ 段階B（符号化の段で描画MLPを送らない）→ 段階C（確率モデルの共有と、特徴の典型構造の辞書）。DL3DVの223シーン（`/datasets/DL3DV`、PINHOLE、約960×540）を、共有の部品を学ぶのに使う。
  - **筋C（分布の形の辞書）**：E036。
  - 筋Aと筋Bの合流点（目標の形）：共有の描画MLPで特徴の意味を揃えたうえで、特徴のスライスの事前分布と辞書を、**先に復号したスライス（共通の特徴空間の値）で問い合わせて**、シーンをまたいで共有する（送らない）。シーンごとの文脈c（座標のMLPとlatent）は意味がシーンごとなので、共有の部品に知識が乗るのは、問い合わせの共通の部分（復号済みのスライス、近傍の復号値）を通してだけ。DCAEの辞書が画像をまたいで効く条件（問い合わせも出力も、全画像で共通の空間にある）を、3DGSで満たす形。E037（筋A）とE035（筋B）は、この形の2つの部品をそれぞれ確かめる。
- 2026-11-23の追記（E034・E036・E040の後）：
  - 学習なしの調査（E034・E036）も、学習済みのcheckpointから短く続ける選別（E040の手順W）も、形の効きを測れなかった。形は、学習の全体の9 run（開発用の3シーン × 3レート）で確かめ、E039の差と並べて読む。
  - 筋Bに、共有の描画MLPを使わない道を足す（[E041](experiments/E041_shared_prior.md)、段階Cの第1版）。
    - 写す先の空間は、共有の確率モデル（座標の文脈より後ろ、辞書を含む）そのもので決める。DL3DVで一緒に学び、送らない。
    - 各シーンは、特徴をOrbit-Lの線形の変換で写し（描画MLPに畳み込むので送らない）、座標の文脈と長さの単位の層（944個の重み）だけを送る。
    - 共有の部品の出力（属性の分布）をシーンごとの部品が読む形ではなく、シーンごとの属性が、固定した共有の分布に合わせて作られる形である。学習が属性を確率モデルに合わせて作る（E034・E036の教訓）ことを、逆向きに使う。
  - 形3の道（E035 → E038 → 共有の描画MLPの上の段階C）は、E041と独立に続ける。
- 評価の分け方（事前に固定）：新テーマの開発には、mipnerf360の開発に使っていないシーンのうち小さい3つ（counter・kitchen・bonsai）を使う。残りの10シーン（bicycle・flowers・stump・treehill・room・garden・train・truck・playroom・drjohnson）は、最終の評価にとっておく。比べる相手はO3（Orbit-T）で、データセットの平均曲線のBD-rateで判定する。
