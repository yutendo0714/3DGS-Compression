# 実験管理の規約と一覧

## 記録の3層

| 層 | 場所 | 内容 | 書く人 |
|---|---|---|---|
| run | W&B project `3dgs-compression-cosa`（group=実験ID、name=`<実験ID>/<dataset>/<scene>/<variant>`） | 学習曲線（`train/*`, `test/*`、x軸`iteration`）、最終指標`final/*`、bitstream内訳`bytes/*`、per-viewテーブル、`run-files` Artifact（config.yaml, launch.json, results.json, ledger.json） | `gsclab.launch`が自動 |
| 台帳 | [`docs/experiments/runs.jsonl`](experiments/runs.jsonl) | 1 run = 1行：実験ID、出力先、W&B URL/ID、commit（本体・COSA）、所要時間、最終PSNR/サイズ | `gsclab.launch`が自動追記 |
| 実験ノート | [`docs/experiments/E???_*.md`](experiments/) | 目的・仮説・設定・対照群・結果表（W&Bリンク付き）・結論・次の行動 | 人（実験の開始時と完了時） |

時系列の作業記録は [`docs/research_log/`](research_log/)（日付ファイル、研究の区切りごと）。

## 実験IDの規則

- `E000`〜`E099`：基盤・ベースライン・診断。`E1xx`：Pilot 1（float版の最小実装）、`E2xx`：Pilot 2（int版）、`E3xx`：本評価。
- 実験ノートは開始時に「目的・仮説・判定基準」を先に書き、結果を見てから基準を変えない。

## 出力ディレクトリ

```
outputs/
├── scaffold15k/<dataset>/<scene>/            E000：全手法共通の初期Scaffold-GS（15K）
├── E001/<dataset>/<scene>/int_lmb<λ>/          各run：config.yaml, launch.json, metrics.jsonl, stdout.log,
│                                               results.json, per_view.json, scene.bin, ledger.json, checkpoints/final.pt
└── <実験ID>/...
```

## ジョブの起動

```bash
# 単発（W&B記録付き）
.venv/bin/python -m gsclab.launch --exp E001 --name ... --module scaffold_codec_int.train \
    --config config/codec30k_mipnerf360.yaml --output outputs/E001/... -- <COSA dotlist overrides>
# まとめて（完了済みはskip、失敗しても次へ進む）
.venv/bin/python -m gsclab.jobs cosa --variant int --dataset mipnerf360 --scenes bicycle --lambdas 0.002
# 長時間キューはtmuxで
scripts/train/tmux_run.sh baselines scripts/train/queue_E000_E001_baselines.sh
```

## 実験一覧

| ID | 名称 | 状態 | ノート |
|---|---|---|---|
| E000 | Scaffold-GS 15K（全13シーン） | 完了（2026-11-16） | [E000_scaffold15k.md](experiments/E000_scaffold15k.md) |
| E001 | COSA-GS int版 ベースライン再現（13シーン×5レート） | 完了（65 run、2026-11-16）。論文QAT値の平均の曲線に対しBD-rate：deep_blending +10.8%、mipnerf360 +9.4%、tandt −7.0%。比較の基準は本環境の実測値 | [E001_cosa_int_baseline.md](experiments/E001_cosa_int_baseline.md) |
| E002 | Pilot 0：3案の利得上限診断 | 完了：G1で3案ともno-go（5シーンすべてで上限 < 5%） | [E002_pilot0_headroom.md](experiments/E002_pilot0_headroom.md) |
| E003 | int版（QAT）でのanchor latent崩壊 | 完了：H1支持（QAT開始5Kで崩壊せずfloatと同等、公式int比 −12.6%）。seed1は途中で崩壊し16Kで回復（qat5k比 +5.2%）。公式int設定のrunは全て2.5〜5Kで一時崩壊 | [E003_qat_latent_collapse.md](experiments/E003_qat_latent_collapse.md) |
| E004 | 崩壊しないQAT：原因除去（丸めlatent文脈）とスケジュール変更、一般性 | Stage 1：H2支持（F2を選択）。Stage 2：H3支持（F2は公式int比 BD-rate −19.6%、deep_blending）。Stage 3（Mip-NeRF 360）は3案を優先するため一時停止 | [E004_collapse_free_qat.md](experiments/E004_collapse_free_qat.md) |
| E005 | 符号化時のステップ調整（学習後β、実bitstream、PSNR/SSIM/LPIPS） | 完了：余地なし（H5不成立。playroomだけのPSNR上の効果） | [E005_encode_time_steps.md](experiments/E005_encode_time_steps.md) |
| E006 | Orbit-R：描画感度に合わせた回転＋方向別ステップ（学習なし、Phase 1R） | 完了：H6不成立（drjohnsonのみ3指標で小幅改善、−1.7%） | [E006_orbit_sensitivity_rotation.md](experiments/E006_orbit_sensitivity_rotation.md) |
| E007 | Set-R：同じanchor内のoffset集合の相関（学習なし、Phase 1R） | 完了：H7不成立（正味 ≤ 0.21%） | [E007_set_offset_geometry.md](experiments/E007_set_offset_geometry.md) |
| E008 | ReCo-R：latent・offset・Gaussスケールの共有構造（学習なし、Phase 1R） | Stage A完了：H8不成立（prototypeは全stream負、latentの空間文脈 +0.3%まで） | [E008_reco_attributes.md](experiments/E008_reco_attributes.md) |
| E009 | Orbit-A：anchorごとの感度白色化基底（学習なし、Phase 1R、E006の障害を除く） | 完了：H9・H9Bとも不成立。LPIPSは10/10、SSIMは9/10、PSNRは6/9のrunで改善（1〜2%） | [E009_orbit_adaptive_basis.md](experiments/E009_orbit_adaptive_basis.md) |
| E010 | 3案の上限のレート依存性（Pilot 0を5点の曲線すべてで、学習なし） | 完了：どの案もレート域でGoに届かない。Setは低レートほど大きく、deep_blendingの最低レートで6.3%・6.1% | [E010_headroom_vs_rate.md](experiments/E010_headroom_vs_rate.md) |
| E011 | Orbit-T：学習する符号化ゲージ（直交Q＋チャネル別ステップ、提案書の最初のGo/No-Go） | 完了：規則上はH11成立（O3 vs 公式float BD −19.3%）・H11-Q不成立。ただし効果はseedのばらつきと同程度 → E012 | [E011_orbit_training.md](experiments/E011_orbit_training.md) |
| E012 | Orbit-Tの追試（3 seed、O0 vs O3、playroom×3レート、ブートストラップ） | 完了：**H12成立**（3 seed平均でBD-rate PSNR −14.1%（5〜95%：−23.4〜−4.3%）、SSIM −11.6%、LPIPS −8.1%）→ G3へ | [E012_orbit_training_replicates.md](experiments/E012_orbit_training_replicates.md) |
| E013 | Orbit-TのG3（drjohnson・room・garden × 3レート × O0/O1/O3 × 2 seed、回転の寄与） | 完了：**H13成立・H13-Q成立**（O3 vs O0のPSNR BD：drjohnson −15.9%、room −8.4%、garden −5.9%。SSIM・LPIPSも全シーンで改善。O3 vs O1：+3.2%・−4.9%・−5.2%、平均−2.3%）→ Phase 2（E019）、KLTの対照（E020） | [E013_orbit_g3.md](experiments/E013_orbit_g3.md) |
| E014 | Set-T：slot無しのrenderer（Scaffold-GSの段から）＋決まった順序でのslotの詰め直し（playroom×3レート×2 seed） | 完了：**H14不成立（この形のSet-Tはno-go）**。S2 vs O0のBD-rate PSNR +22.3%。分解：符号化側は効いた（詰め直しでmaskのstreamが約65%減、全体の3.5〜5.4%）が、slot無しのrendererが同じλで0.44〜0.63 dB低い。slot無しのScaffold-GS 15Kは30.14 dB（公式31.04）で、21%のanchorが潰れていた → E015 | [E014_set_training.md](experiments/E014_set_training.md) |
| E015 | Set-Tの対称性の崩し：offsetの初期値をU[−1/2, 1/2]³に（段階A＝Scaffold-GS 15Kの関門G15a、段階B＝E014と同じ12 run） | 完了：**G15a不成立**（29.586 dB、関門30.944）→ 段階Bなし。潰れたanchorは0.0%になったが、画質はE014より0.55 dB低い → 潰れは原因ではない。残る差はanchorの数（107K vs 公式222K）→ E017 | [E015_set_uniform_init.md](experiments/E015_set_uniform_init.md) |
| E016 | ReCo-T：復号器が座標から決められる領域コード（B = 128・32セル、L = 4）をCOSAの文脈に加える（playroom×3レート×2 seed） | 完了：**H16不成立・小さい改善**（R1 vs O0のBD-rate：PSNR −6.6%（5〜95%：−14.6〜+1.5%）、SSIM −13.1%、LPIPS −9.0%）。コードは主にlatentの情報を置き換えた（latent＋特徴 −2.2〜−3.5%、コード +1.3〜2.9%）→ E018 | [E016_reco_training.md](experiments/E016_reco_training.md) |
| E017 | Set-T：公式のScaffold-GS 15Kから出発し、コーデックの段でrendererを差し替える（段階A＝関門G17a、S2o λ=0.004の1 run。段階B＝S2o・S1oの12 run） | 完了：**G17a不成立**（30.233 dB、関門30.802）→ 段階Bなし。サイズはO0より11.9%小さい（maskが半分以下）が、0.67 dB低い。anchorの数をそろえても画質は戻らず、不足はslot無しのヘッドそのもの | [E017_set_swap.md](experiments/E017_set_swap.md) |
| E018 | Orbit-T＋ReCo-T：2つを1つのコーデックに（OR vs O3で、ReCo-TがOrbit-Tの上に得を足すか。playroom×3レート×2 seed） | 完了：**H18不成立 → ReCo-Tの得はOrbit-Tと重なる**（OR vs O3：PSNR +5.9%、SSIM −4.4%、LPIPS −2.9%。OR vs O0はPSNR −8.6%）。Orbit-Tの上では、コードは特徴のビットを置き換え、正味はほぼ0 | [E018_orbit_reco.md](experiments/E018_orbit_reco.md) |
| E019 | Orbit Phase 2：整数版（F2の上）でのOrbit-T（OI vs F2、playroom・room × 3レート × 2 seed） | 完了：**H19不成立**（OI vs F2のPSNR BD：room −7.6%（SSIM −9.3%、LPIPS −9.3%）、playroom +1.5%）→ 分岐「整数版への移植で得が失われる」。調査：回転・ステップ・同じλでのサイズ削減（約−3%）はfloat版と同じで、playroomの差はPSNRのseedの揺れの中。全24 runが別プロセスでビット一致 | [E019_orbit_int.md](experiments/E019_orbit_int.md) |
| E020 | Orbit-Tの回転 vs 固定したKLT（SHTC型の対照、O3 vs OK、room × 3レート × 2 seed） | 完了：**H20不成立**（O3 vs OK：PSNR +0.4%、SSIM −3.8%、LPIPS −3.5%）→ 分岐「得の主な部分はステップの割り当て。学習する回転はKLTより良くない」（OK vs O1：PSNR −5.0%） | [E020_orbit_klt.md](experiments/E020_orbit_klt.md) |
| E021 | Orbitの次の形：一般の線形ゲージ（OL）とKLTから始める回転（OKR）、room × 3レート × 2 seed | 完了：**H21-L・H21-K不成立**（OL vs O3：PSNR +1.4%、SSIM +0.5%、LPIPS +0.1%。OKR vs OK：PSNR +0.1%、SSIM −3.8%、LPIPS −3.5%）→ 分岐「一般の線形ゲージも、KLTからの開始も、Orbit-Tを改善しない」。O3・OL・OKRは同じλでサイズ±0.9%、PSNR 0.06 dB以内に着き、どれも特徴のKLTには行かない（線形ゲージの族はOrbit-Tで飽和）。O3を方法のまま | [E021_orbit_gl.md](experiments/E021_orbit_gl.md) |
| E022 | ReCo-S：anchorごとの量子化ステップ（復号済みの文脈から予測、Orbit-Tの上）、RS（offset・Gaussのスケール）とRSF（＋特徴）、room × 3レート × 2 seed | 完了：**H22-S・H22-F不成立**（RS vs O3：PSNR +14.2%、SSIM +8.5%、LPIPS +7.7%。RSF vs O3：PSNR +13.8%、SSIM +10.7%、LPIPS +9.3%。RS・RSF vs O0もPSNR +4.4〜+4.5%）→ 分岐「復号済みの文脈から予測するanchorごとのステップは、Orbit-Tを改善しない」。対象のstreamのバイトはほぼ変わらず、全12 runでlatentから特徴へビットが移った。頭の散らばりはln gの標準偏差で最大0.23（半数のrunで範囲の端に張り付く）。次の形の領域コードは、E026のH26-0ですでに閉じた | [E022_reco_steps.md](experiments/E022_reco_steps.md) |
| E023 | Orbit-Tを開発に使っていないシーンで評価（float版、O0 vs O3、mipnerf360の7シーン＋tandtの2シーン × 3レート × seed 0、データセットの平均曲線でGo基準−5%） | 完了：**H23-M・H23-Tとも不成立**（O3 vs O0の平均曲線のPSNR BD：mipnerf360 −0.06%、tandt +1.54%。SSIM −2.68% / −3.72%、LPIPS −3.07% / −3.45%）→ 得は開発に使っていないシーンへ持ち越されない。O3は27点中26点で小さい（平均−2.11%、PSNRの差の中央値+0.009 dB）。節約は主にlatentから。Phase 3には進まない | [E023_orbit_heldout.md](experiments/E023_orbit_heldout.md) |
| E024 | ReCoの余地：学習済みのOrbit-Tで、anchorごとのステップを理想的に割り当てたときの得（学習なしの調査、roomのO3 × 3レート × 2 seed、同じPSNRでのファイル全体の節約） | 完了：**H24-0（余地は小さい）**（S = +1.87%、α = 0.5・R = 2。α = 1は+0.53%。高レートの近似の予測13〜32%に対し、同じビットでの得は0.03 dB以下。公式floatの上では+3.67%（記述））。最適の割り当ての散らばりは大きい（ln ステップの標準偏差0.7〜0.8、ReCo-Sが学んだのは0.03〜0.07）。方向の決定はE025に移した | [E024_reco_oracle.md](experiments/E024_reco_oracle.md) |
| E025 | ReCoの余地（2）：正確なビットと実際の誤差で選ぶ、Lagrangeの理想の割り当て（学習なしの調査、E024と同じ対象。ReCoのステップの方向を続けるかはE025で決める） | 判定：**H25-A（余地は大きい）**（S_L = +5.33%、学習し直した傾きで+5.80%）。ただし、丸めの運を除くと+2.68%。streamの間でビットが大きく動く（特徴へ約3%）ため、空間の割り当てでない部分を次で切り分ける | [E025_reco_lagrangian.md](experiments/E025_reco_lagrangian.md) |
| E026 | ReCoの余地（3）：理想の割り当ての得の出どころ（streamの全体のステップだけの対照）と、復号器が実際に取れる分（真のwの上限、復号器の情報からの予測、領域ごとの符号）。学習なし、roomのO3の6 run | 完了：**H26-0（試す価値がない）**（Δ = +1.93%：pred(0.5) +2.68% − stream +0.75%。真のwの上限は+3.53%、復号器の情報からの予測でその約76%。領域コードは副情報が重く正味+0.76%まで）→ ReCoのステップの方向を閉じる | [E026_reco_sources.md](experiments/E026_reco_sources.md) |
| E027 | Orbitの次の形の余地：回転した座標での、チャネルの組（8ch × 4）の自己回帰の確率モデル（学習なし、roomのO3の6 run、補正のモデルの重みを数えた正味の節約） | 完了：**H27不成立**（G_AR = −0.51%、linear。mlp32 −1.22%、mlp32_scale −1.28%）。学び方の目的が評価とずれ、0から始める分散だけの補正が補正なしより悪くなった → 方向の決定はE028に移した | [E027_orbit_ar.md](experiments/E027_orbit_ar.md) |
| E028 | Orbitの次の形の余地（2）：E027のチャネルの組の自己回帰を、評価と同じビット（丸めたシンボル）に合わせて学ぶ（E027の目的が評価とずれていたため。方向の決定はE028で行う） | 判定：**H28不成立**（G_AR′ = −0.11%、6つの系すべてが正味マイナス。取り置いた半分の節約は、λ = 0.0006で特徴の最大1.1%、λ = 0.008では過学習でほぼ0以下）→ Orbit-Tの座標では、チャネルの組の自己回帰の余地は小さい。O3を方法のまま | [E028_orbit_ar_hard.md](experiments/E028_orbit_ar_hard.md) |
| E029 | ReCoの余地（4）：E026の調査（復号器が実現できるanchorごとのステップの割り当て）を、開発に使っていない9シーンのO3（E023の27 run）で。領域のブロックは6つ（8〜256）を事前に固定。データセットの平均でΔ ≥ 2%ならReCo-S2の学習を設計（H29-M・H29-T） | 完了：**H29-M成立**（mipnerf360：Δ = +4.12%、runごとの中央値+2.59%、21 runのうち18 runが2%以上。同じビットでのPSNRの得は平均+0.018 dB）、**H29-T不成立**（tandt：Δ = −0.64%）→ ReCo-S2（領域コードの形、B = 128）をmipnerf360で設計 | [E029_reco_heldout.md](experiments/E029_reco_heldout.md) |
| E030 | Set-R（1）：描画MLPの出力の行を、slotの番号ではなくanchorの中のoffsetの順位（決まった方向への射影の順）で割り当てる。段階A＝Scaffold-GSの段の画質の関門（playroom、seed 0、1 run） | 完了：**G30a成立**（30.977 dB、関門30.944、公式31.044。offsetの89.1%で順位がslotの番号と違い、ラベルは実際に働いた。anchorは公式より23%少ない）→ 段階B（COSAの段）を別のノートで設計 | [E030_set_rank.md](experiments/E030_set_rank.md) |
| E031 | Set-R（2）：Orbit-Tの上で、描画MLPの行を有効なoffsetの順位で割り当て、有効なslotを順位の順に先頭へ詰める（maskの費用がH(K)になる）。段階B0＝roomの順位のScaffold-GS 15K（関門G31a）、段階B＝room × 3レート × 2 seed、O3（E013）と比べる | 完了：**G31a不成立**（roomの順位のScaffold-GS 15K：31.194 dB、関門31.304、公式31.404）→ 段階Bは回さない。公式はoffsetの約半分を0のまま休ませる（room 55.2%）が、順位のラベルでは休ませられない（1.8%）。anchorは最初の成長から少ない（−18%） | [E031_set_rank_codec.md](experiments/E031_set_rank_codec.md) |
| E032 | ReCo-S2（領域コードの形）：Orbit-Tの上で、B = 128のブロックごとに送る符号でanchorのステップを変える（streamごとに平均0、符号を読むネットワークなし）。mipnerf360の開発に使っていない7シーン × 3レート × seed 0、E023のO3とデータセットの平均曲線で比べる | 事前登録（2026-11-22 06:55。H32：OR2 vs O3でPSNR BD ≤ −2%、SSIM・LPIPS ≤ 0。tmux `e032`、21 run） | [E032_reco_regions.md](experiments/E032_reco_regions.md) |
| E033 | 辞書の文脈（1）：DCAEの辞書とcross-attentionを、COSAの融合した文脈にそのまま入れる（シーンごとの辞書、N = 64、d = 16、約6 KBを送る）。新テーマの開発用の3シーン（counter・kitchen・bonsai）× 3レートの予備実験、O3（E023）と比べる | 完了（2026-11-23 15:11）：**H33成立**（seed 0）。OD vs O3のBD-rateは、PSNR −3.30%、SSIM −3.11%、LPIPS −2.35%。シーンごとには、counter −11.24%、kitchen −1.75%、bonsai +1.26%。得はcounterのλ0.008の1点（+0.537 dB）に大きく寄る。この点は、E023でO3が公式から外れた点（−0.487 dB）。特徴のstreamの差は、latentのチャネルの潰れ方の差とそろって動く。2 seedの判定はE043 | [E033_dict_context.md](experiments/E033_dict_context.md) |
| E034 | 文脈の余地の地図（新テーマの調査、学習なし）：COSAの確率モデルに足せる材料（容量、自分の先のstream、近傍、2パスの空間の自己回帰、チャネルの自己回帰、辞書のブロック）ごとに、学習済みの属性のままで何ビット減るかを、COSAの確率モデルの補正として当てはめて測る。開発用の3シーン × 3レート、O3（E023） | 完了（2026-11-22 18:11）：**H34の5つとも不成立**。V0に対するファイルの節約（9 runの平均）は、V1 +0.36%、V2 +0.28%、V3 +0.35%、V4 +0.35%、V5 +0.52%（最大、特徴だけ）、V6 +0.05%（同じ大きさのMLPのV6c +0.12%より小さい）。学習済みの属性に後から足せる文脈は小さい。学習の中の形（E033・E037）と形3（E035・E038）を先にする | [E034_context_headroom.md](experiments/E034_context_headroom.md) |
| E035 | 形3の関門：シーンをまたいで共有する描画MLP（DL3DVの8シーンで同時に学び、固定し、送らない。幅32と128）で、Scaffold-GS 15Kの段の画質がどれだけ落ちるか。開発用の3シーン、公式の段・乱数のMLPと比べる | 完了（2026-11-23 02:34）：**G35a不成立**。3シーンの平均PSNRはA0 30.546 dBに対して、A-S128 −0.109 dB、A-S32 −0.147 dB（乱数のMLP −3.08 dB）。S128はSSIM・LPIPSではA0と同じか良く、anchorは16%少ない。E038は回さない。次の形はシーンごとのFiLM（E042） | [E035_shared_render.md](experiments/E035_shared_render.md) |
| E036 | 分布の形の辞書（経路d、調査、学習なし）：COSAのガウスの表の代わりに、ほかの開発用シーンで数えた「スケールの段ごとの表」を使ったら何ビット減るか。E034と同じ9 run | 完了（2026-11-22 18:18）：**H36不成立**（T_loso +0.01%）。自分のrunで数えた表（T_in）でも+0.02%、σの合わせ直し（G_loso）も+0.02%。COSAのシンボルは離散化ガウスにほぼそのまま合っている（学習がそう作る）。表で測れたのは特徴の91%・latentの100%。offset・position scalingは大半が表の外（σ > 7.6）。経路(d)は、学習の中で使う形（混合・裾の重い形）として残す | [E036_shape_tables.md](experiments/E036_shape_tables.md) |
| E037 | DCAEの確率モデルの形（形1b）：特徴を4つのチャネルのスライスに分けて順に復号し、各スライスの事前分布を「文脈＋先に復号したスライス」で問い合わせる（OS）、さらに辞書を読む（OSD）。E033と2 × 2。開発用の3シーン × 3レート、O3（E023）と比べる | 完了（seed 0、2026-12-04。**H37-S：規則では成立**（OS vs O3：PSNR BD −2.41%）、ただし同じサイズで+0.068 ± 0.061 dB、O3の崩れた点を除くと+0.010 dB。**H37-D：規則では成立**（OSD vs OS：−2.06%）、ただし同じサイズで−0.083 ± 0.068 dB・BD-PSNR −0.021 dBと逆の向きで、平均の曲線の端の崩れによる計算の作り物と読む。2 seedはE043のpart c、Aの段の後はE053） | [E037_feature_slices.md](experiments/E037_feature_slices.md) |
| E038 | 形3の段階B：共有の描画MLPを固定して、COSAの符号化の段でも送らない（公式のfloatと比べる）。開発用の3シーン × 3レート | 回す（2026-11-23 04:38、実験の方針の変更：途中の指標の関門で最終の指標の実験を止めない。G35aの不成立は記録に残す。S128、H38は事前登録のまま。tmux `e038`） | [E038_shared_render_codec.md](experiments/E038_shared_render_codec.md) |
| E039 | 新テーマの予備実験の物差しの誤差：開発用の3シーン × 3レートで、O3をseed 1で学習し直し、seed 0とのBD-rate（何も変えないときの差）を測る（記述のみ。E043の参照） | 事前登録（2026-11-22 13:39、判定なし。tmux `e039`、E033のキューの後、`configs/gpu_order.txt`の順。2026-11-23 08:38、順番を軸の組に上げた） | [E039_o3_seed_reference.md](experiments/E039_o3_seed_reference.md) |
| E040 | 学習で安く選別する方法（手順W）の検証：学習済みのcheckpointから5,000回だけ、新しい部品あり・なしで学習し直して比べる。Orbit-Tの学習の得（E012のplayroom、−14.1%）を再現するか。O0のseed 1・2 × 3レート、C・T・C′の15 run | 完了（2026-11-23 00:35）：**H40-T不成立**（T vs C、2つの出発点の平均−5.23%：seed 1で−9.64%、seed 2で−0.81%）、**H40-N不成立**（C′ vs C +6.64%）→ 手順Wは選別に使わない。視点の順だけで、点ごとにPSNRが0.13 dBまで動く。学習の全体のOrbit-Tの得の大半はlatentのstreamに出るが、手順Wではlatentがほとんど動かない（学習の初めの段で決まる）。新しい部品は最後の学習率では約1/3しか育たない。形の選別は学習の全体で行い、E039と並べて読む | [E040_warmstart_screen.md](experiments/E040_warmstart_screen.md) |
| E041 | 段階Cの第1版（形2）：COSAの確率モデル（座標の文脈より後ろ）と辞書（128項目）を、DL3DVの6シーンで一緒に学び、開発用のシーンでは固定して送らずに使う（シーンごとに送るのは944個の重みだけ、ゲージはOrbit-L）。開発用の3シーン × 3レート、O3と比べる | 事前登録（2026-11-23 01:00。H41：PD vs O3でPSNR BD ≤ −1%、かつSSIM・LPIPS ≤ 0。tmux `e041`、試運転 → DL3DVのScaffold-GS → 学ぶ段 → 9 run） | [E041_shared_prior.md](experiments/E041_shared_prior.md) |
| E042 | 形3の次の形：共有の描画MLP（E035のS128、固定、送らない）に、シーンごとのFiLM（隠れ層のγ・β、S128で1,536 B、送る）を足す。段階A（Scaffold-GS 15K、開発用の3シーン）で関門、段階B（COSAのfloat、3シーン × 3レート、O0と比べる。2026-11-23 04:38の方針の変更で、G42aに関係なく回す） | 段階A完了（2026-11-23 15:59）：**G42a成立**。A-S128Fの3シーンの平均PSNRは30.588 dB（A0 30.546 dB、+0.042 dB）、SSIM・LPIPSもA0より良く、anchorは16.2%少ない。シーンごとには、counter −0.106 dB、kitchen −0.100 dB、bonsai +0.332 dB。段階Bの9 runを回す（H42：SBF vs O0でPSNR BD ≤ +1%。tmux `e042`） | [E042_shared_render_film.md](experiments/E042_shared_render_film.md) |
| E043 | 新テーマの開発用の系を2 seedで読み直す：O0・OD・OS・OSD・PD・SB・SBFにseed 1を足し（63 run、O3のseed 1はE039）、各仮説（H33・H37-S・H37-D・H38・H41・H42）の同じ基準を、2 seedの平均曲線に当てる | 事前登録（2026-11-23 04:38、04:52にseedを3つから2つに改めた。各系のseed 0の9 runの後に回す。08:38、キューを3つの部分（a：PD、b：O0・SB・SBF、c：OD・OS・OSD）に分け、各組のseed 0の後に順番を置いた） | [E043_two_seeds.md](experiments/E043_two_seeds.md) |
| E044 | 形3の3つ目の形：共有の描画MLP（隠れ層128）を、DL3DVの8シーンで各シーンのFiLMと一緒に学び（P128F）、固定して開発用のシーンでFiLMを学ぶ。段階A（Scaffold-GS 15K）と段階B（COSAのfloat、3シーン × 3レート × 2 seed） | 事前登録（2026-11-23 05:43。H44：SBP vs O0でPSNR BD ≤ +1%、H44-P：SBP vs SBFでPSNR BD ≤ −0.5%・SSIM・LPIPS ≤ 0、2 seedの平均曲線。tmux `e044`） | [E044_shared_render_film_pretrain.md](experiments/E044_shared_render_film_pretrain.md) |
| E045 | 外部の辞書の効き目を分ける：E041と同じ共有の確率モデルを辞書なしで学び（P6、DL3DVの同じ6シーン）、送らずに使う。開発用の3シーン × 3レート × 2 seed、E041のPDと比べる | 事前登録（2026-11-23 05:55。H45：PD vs PでPSNR BD ≤ −0.5%、SSIM・LPIPS ≤ 0、2 seedの平均曲線。tmux `e045`） | [E045_shared_prior_no_dict.md](experiments/E045_shared_prior_no_dict.md) |
| E047 | 外部の辞書を、どのシーンでも意味が同じ量で問い合わせる：復号済みのanchorの並び（anchorの間隔を単位にした、向きによらない25個の記述子）を幾何の符号器で読み、シーンごとの写像PでCOSAの座標の文脈に足す。G（シーンごとに学ぶ）・GM（DL3DVの6シーンで学んだ符号器、送らない）・GD（符号器と典型的な局所構造の辞書128項目、送らない）。開発用の3シーン × 3レート × 2 seed、O3と比べる | 事前登録（2026-11-23 16:32。H47：GD vs O3でPSNR BD ≤ −1%、H47-D：GD vs GMでPSNR BD ≤ −0.5%、H47-G：G vs O3でPSNR BD ≤ −1%、どれもSSIM・LPIPS ≤ 0、2 seedの平均曲線。tmux `e047a`・`e047b`） | [E047_geo_context.md](experiments/E047_geo_context.md) |
| E046 | 共有の確率モデルと辞書を学ぶシーンを、DL3DVの6から24に増やす（E041の形のまま）：PD24（辞書あり）・P24（辞書なし）。新しい18シーンは、E035の8シーンを除く215シーンを決まった順に取る（Scaffold-GS 15Kが止まるか、anchorが40万を超えるシーンは飛ばす）。開発用の3シーン × 3レート × 2 seed | 事前登録（2026-11-23 19:06。H46-S：PD24 vs PD6でPSNR BD ≤ −0.5%、H46-D：PD24 vs P24でPSNR BD ≤ −0.5%、H46：PD24 vs O3でPSNR BD ≤ −1%、どれもSSIM・LPIPS ≤ 0、2 seedの平均曲線。tmux `e046a`・`e046b`） | [E046_more_scenes.md](experiments/E046_more_scenes.md) |
| E048 | 外部の辞書は共有して送らず、COSAの確率モデルはシーンごとに合わせて送る（学ぶ段の結果から始める）：AD（辞書あり）・A（辞書なし）。開発用の3シーン × 3レート × 2 seed | 事前登録（2026-11-27 14:52。H48：AD vs O3でPSNR BD ≤ −1%、H48-D：AD vs AでPSNR BD ≤ −0.5%、どれもSSIM・LPIPS ≤ 0、2 seedの平均曲線。tmux `e048a`・`e048b`） | [E048_dict_prior_adapted.md](experiments/E048_dict_prior_adapted.md) |
| E049 | 潰れない幾何の辞書：問い合わせを、シーンのanchorにわたって中心化・規格化し、cosineで項目を選ぶ（GDN6）。開発用の3シーン × 3レート × 2 seed | 完了（2026-12-02。H49：GDN vs O3 +1.08%、H49-D：GDN vs GM +2.02%、どちらも不成立。辞書は使われるが得はない） | [E049_geo_dict_norm.md](experiments/E049_geo_dict_norm.md) |
| E050 | 共有の確率モデルのずれの診断（学習なし）：E041・E045の固定した共有の確率モデルが、学習済みの属性にどれだけ合っていないか。チャネルごとの較正と、シーンごとのheadで何ビット戻るか | 完了（2026-11-29。H50-calはPD・Pとも不成立、H50-ctxはPで成立・PDで不成立） | [E050_prior_calibration.md](experiments/E050_prior_calibration.md) |
| E051 | 共有の幾何の符号器を、別のseedでもう一度学ぶ（GDb・GMb）：H47の再現と、学ぶ段どうしの揺れ。開発用の3シーン × 3レート × 2 seed | 事前登録（2026-11-29 19:06。H51・H51-N・H51-D・H51-DN・H51-P。tmux `e051a`・`e051b`） | [E051_pretrain_seed.md](experiments/E051_pretrain_seed.md) |
| E052 | 学習の終わりの揺れ：O3の18本から2,500回続ける。C（最後の学習率のまま）・A（1/100まで下げる）、それぞれ視点の順を変えた2本（72 run） | 完了（2026-12-03。H52-N：A′ − AのRMS 0.018 dB vs C′ − C 0.110 dB、成立。H52-G：A vs C +0.413 ± 0.039 dB、成立） | [E052_end_of_training.md](experiments/E052_end_of_training.md) |
| E053 | 新テーマの各系（O0・O3・OD・PD・P・G・GM・GD・GDN）の各runに、E052のAの段を当てて読み直す（153本、記述）。後から終わる系は部分bで足す | 事前登録（2026-12-03 09:13。判定なし。辞書の組がAの後に見える差で上回れば、対照を足して事前登録し直す。tmux `e053`） | [E053_anneal_all_arms.md](experiments/E053_anneal_all_arms.md) |
| E054 | これからの事前登録の手順に、Aの段を入れるかを、E053の結果に当てる規則で決める（新しいrunなし） | 事前登録（2026-12-03 09:14。H54：各系でAの後 vs 30,000回の対応のある比べが、平均 > 2 SE、かつdrop-oneの最小値 > 0） | [E054_anneal_recipe.md](experiments/E054_anneal_recipe.md) |
| E055 | 共有の知識はどこで移らなくなるか（学習なしの記述、レビューのP1）：確率モデルのhead（mask、Gaussのスケール、position scaling、特徴）を、同じシーンのcodecのseed違い（S1）、Scaffold-GSの段をseed 1で学び直した表現（S2、中身は同じで出発点だけ違う）、別の開発用シーン（S3）、DL3DVの12シーン（S4）から移し、対象のrun自身で当てはめたもの（SELF）と比べる。問い合わせは、復号済みの特徴の描画応答など、シーンの座標によらない量 | 事前登録（2026-12-03 11:28。判定なし。S2・S4の読み方と、その後の分岐を固定。GPUはtmux `e055`、probeは`gsclab.probes.transfer`） | [E055_transfer_probe.md](experiments/E055_transfer_probe.md) |
| E056 | 特徴を先に復号し、maskをシーンごとの小さなhead（復号した特徴の描画応答からのロジスティック回帰＋slotの自己回帰、重みはfp16で送る）で符号化する（学習なし、実バイト。SetCOSAの次の形）。O3の開発用18本と、O3 ＋ Aの段（E053）の18本 | 完了（2026-12-04 02:22。**H56成立**：18本で−0.446%（seed 1：−0.450%）、**H56-B成立**：−0.437%。全runで復号した値が一致。BD-rate −0.42%、同じサイズで+0.0053 ± 0.0003 dB（18/18）。O3を土台にする系の標準の部品にする） | [E056_mask_head.md](experiments/E056_mask_head.md) |
| E057 | anchorの座標の八分木を、すでに復号した隣の占有で条件づけて符号化する（偶奇の8つの組でまとめて復号、シーンごとのロジスティック回帰の重み601個をfp16で送る。学習なし、実バイト。E056と重ねられる）。O3の開発用18本 | 完了（2026-12-04 03:50。**H57成立**：18本で−0.535%（seed 1：−0.538%）、全runで復号した値が一致。BD-rate −0.59%、同じサイズで+0.0072 ± 0.0011 dB（18/18）。E056と重ねて−0.98%。O3を土台にする系の標準の部品にする） | [E057_geom_context.md](experiments/E057_geom_context.md) |
| E058 | 送るネットワーク（確率モデルと描画MLP、fp16で53 KB）を、Aの段の中で量子化に慣らして、8ビット・4ビットの整数＋fp16の行のスケールで送る（QN8・QN4、O3の18本から、比べる相手はE053のO3 ＋ A） | 事前登録（2026-12-04 04:37。H58-8・H58-4：18点の同じサイズでの差が平均 > 2 SEかつdrop-oneの最小 > 0、かつPSNR・SSIM・LPIPSのBD-rate ≤ 0。tmux `e058`、GPUの順番はE053の後、E055の前） | [E058_quantised_networks.md](experiments/E058_quantised_networks.md) |
| E059 | セルに1つだけのanchor（座標の細かいL = 1・2レベル）をセルの中心へ動かし、offsetで補って、細かいレベルを送らない（学習なし、学習済みの状態から符号化し直して評価。E056・E057と重ねる。符号器がLを選ぶ）。O3の開発用18本 | 完了（2026-12-06 03:10。**H59成立**：18本すべてL = 2を選び、L = 0に対してBD-rate −2.01% / −2.45% / −2.36%、同じサイズで+0.028 ± 0.003 dB（18/18）。E056・E057と合わせて元のO3より−3.14%、画質は同じ。O3を土台にする系の標準の部品にする） | [E059_snapped_anchors.md](experiments/E059_snapped_anchors.md) |
