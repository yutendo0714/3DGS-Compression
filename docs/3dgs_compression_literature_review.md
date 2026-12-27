# 3DGS圧縮 研究動向サーベイ(2023〜2026年10月)

Oct 21, 2026 · @遠藤祐宇音

## 要旨

3DGS圧縮は、2023年末の「プルーニング+量子化」から3年弱で、Mip-NeRF 360の平均734MBを数MB(100〜200倍規模)まで縮める段階に達しました。2026年の研究の重心は「さらに縮める」から「速く復号し、既存コーデックや標準に乗せ、動的シーンへ広げる」へ移っています。

- **圧縮率の到達点**:HAC++(TPAMI 2025)が3DGS比で平均100倍超を報告。公開リーダーボードではSmol-GSがMip-NeRF 360で5.86MB・PSNR 27.76dB(元の3DGSは734MB・27.21dB)。ECCV 2026のKISS-GSは画像ベースの単純な構成で228倍、SpeedyGS(2026年7月)は最大160倍を主張しています。
- **3つの主流**:(1) アンカー+学習エントロピーモデル(HAC系、ContextGS、CAT-3DGS、HEMGS、MoP)はRD性能が最上位。(2) 2D画像化+既存コーデック(SOG→CodecGS→GSICO/KISS-GS/LGSCV/RDCompGS)は互換性と実装の容易さ。(3) コンパクション(OMG、MaskGaussian、GaussianSpa、REFINE、NanoGS)は描画速度とVRAMも同時に削減。
- **学習不要・フィードフォワード化**:FCGS(ICLR 2025)以降、学習済み3DGSを数秒で圧縮する手法が急増しました(LocoMoco、LayeredCGS、RaPTGS、POTR、TSGL、GSICO)。学習画像やカメラ情報のない配布済みアセットにも使えます。
- **実用性への転換(2026年)**:復号の高速化(SpeedyGS、Voxel-GS)、プラットフォーム間でビット一致する整数推論(COSA-GS)、GPUのテクスチャ圧縮形式への対応、パケットロス耐性、専用ハードウェア(28nm・0.219W)まで研究対象が広がりました。
- **プログレッシブ・可変レート**:PCGS(AAAI 2026)、GoDe、ProGS、SCAR-GS、EvoGS、Matryoshka GS、誤差上限を保証するPLEDGEなど、1本のビットストリームを帯域に合わせて使う設計が増え、MPEGの要件とも一致しています。
- **動的シーンが主戦場**:オンライン自由視点映像の1フレームあたりの容量は、QUEEN約0.7MB→iFVC 0.1MB→D-FCGS 0.09〜0.18MB(最適化不要)と縮小。4DGS圧縮はMEGA(125〜190倍)、RD4DGS(91倍)、Layered 4D-Rotor GS(22.3倍)。最長30分の長尺にはPackUVが対応し、動画コーデック転用(GIFStream 30Mbps、PackUV、TSOG、GSCV)が有力な道筋です。
- **生成モデルの導入**:ExGS(100倍超)、NiFi(0.1MBまで、1000倍が目標)、GenSplatCodecなど、超低レートでは拡散モデルによる「生成的な復号」が使われ始めました。フィードフォワード3DGSでは、Gaussianでなく中間特徴を符号化する方式(CodecSplat:1シーン約3〜108KiB)も登場しています。
- **評価の見直し**:PSNR/SSIM/LPIPSでは圧縮特有の歪みを捉えきれないことが主観評価(3DGS-IEval-15K、3DGS-VBench、GScomp-QA)で示され、GS専用の客観指標(GS-PQM)が出始めました。
- **標準化**:MPEGはGaussian Splat Coding(GSC)を探索中です(I-3DGS/A-3DGSの2トラック、29ユースケース、9つの共同探索実験)。動的テスト素材の募集は2026年10月15日に締め切られ、CfPの発行日はまだ決まっていません。Khronosは`KHR_gaussian_splatting`を2026年9月3日に批准し、SPZ圧縮拡張はドラフト段階です。

## 調査範囲と方法

2026年10月21日時点で、サーベイ4本とリーダーボード、主要会議の採択リスト、arXivの月別リストを洗い、約170本を本文と付録で扱いました。arXivの3DGS圧縮関連論文は2026年7〜9月に29本と過去最多で、GS論文全体に占める割合も7.0%に上がっています。

&#91;embedded content: arxcompass(arXivのGS論文月別リスト)を本調査でキーワード抽出 · 2024年1月〜2026年10月18日 · 日付はリスト掲載日\]

- **情報源**:サーベイは3DGS.zip(CGF 2025)、Ali et al.(2025)、SUCCESS-GS(2025年12月公開、2026年10月まで更新)、Wu et al.(MLMC 2025)。会議はICLR・CVPR・ICCV・ECCV・NeurIPS・ICML・AAAI・WACV・3DV・SIGGRAPHの2024〜2026年の採択リストを検索しました。arXivはGS論文の月別リスト(2023年8月〜2026年10月18日、3,701本)からキーワードで抽出し、標準化はMPEG会合の報告とKhronos・業界の公表資料によります。
- **数値の扱い**:手法ごとの数値の多くは論文のアブストラクトや会議ページにある著者の報告値で、独自に再現したものではありません。条件をそろえた比較はベンチマーク章(3DGS.zipリーダーボード)に限っています。
- **限界**:arXivの月別リストは全arXivの一部で、キーワード抽出のため漏れや誤検出があります(図は傾向を見るためのものです)。2026年の論文の多くは査読前です。CVPR 2026は部分的な一覧に頼っており、開催中のMPEG第156回会合(10月19〜23日)の結果は反映していません。

## 背景と用語

3DGSが重いのは、1シーンに数百万個あるGaussianがそれぞれ59個の浮動小数点値を持つためです。そのうち48個(約81%)が視点依存の色を表す球面調和(SH)係数で、残りは位置3・スケール3・回転4・不透明度1です。fp32では1個236バイトになり、Mip-NeRF 360の平均で734MBに達します。

削れる冗長性は大きく5種類あります。どの冗長性を狙うかで手法の系統が分かれます。

1. **プリミティブ数の過剰**:密度制御(densification)が作る余分なGaussian → プルーニング、マージ、密度制御の改良
2. **数値精度の過剰**:fp32は不要 → スカラー量子化、ベクトル量子化(VQ)、混合精度
3. **空間的な相関**:近傍のGaussianは属性が似ている → アンカー共有、コンテキストモデル、2Dマップ化+画像コーデック
4. **SHの高次成分**:多くの領域では視点依存性が弱い → SH次数の削減・蒸留、球面ガウスやニューラル色への置換
5. **時間方向の相関**(動的シーン):フレーム間で大半が変わらない → 動き補償、残差符号化、動画コーデック

### 用語の区別

- **コンパクション(compaction)と圧縮(compression)**:3DGS.zipサーベイの定義では、前者はGaussianの数を減らすこと、後者はファイルサイズを減らすことです。コンパクションは描画速度とVRAMも改善しますが、圧縮だけでは復号後に同じ数を描画するため描画コストは下がりません。
- **非構造化/構造化**(Ali et al. 2025):各Gaussianを独立に扱うか、アンカー・グラフ・コンテキストで関係をモデル化するか。
- **Parameter compression/Restructuring compression**(SUCCESS-GS 2025):属性値そのものを削るか、表現の構造(アンカー、ニューラル場、LoD)を作り替えるか。
- **符号化に何が要るか**:シーンごとに学習画像で最適化する**per-scene型**、学習済みモデルだけで動く**学習不要(post-training)型**、ネットワーク1回の推論で符号化する**フィードフォワード型**。2025年以降、後の2つが急増しています。

### 評価の作法

- **静的シーン**:Mip-NeRF 360(9シーン)、Tanks and Temples(train/truck)、Deep Blending(2シーン)が標準です。8枚に1枚をテスト画像とし、長辺1600pxまで縮小する3DGSの慣例に従います。指標はPSNR/SSIM/LPIPSとサイズ(MB)で、RD曲線やBD-rateで比べます。
- **動的シーン**:N3V(Neural 3D Video)、MeetRoom、Technicolor、Google Immersiveなどで、1フレームあたりのMBやMbpsを報告します。
- **比較時の注意**:アンカー型はScaffold-GS比、他は3DGS比で倍率を出すことが多く、倍率だけでは比べられません。符号化・復号時間、FPS、学習時のVRAMを報告しない論文もあります。

## 年表:4つの波

2023年末の初期研究から約3年で、研究の重心は「数と精度を削る」ことから「配って使える形にする」ことへ移りました。各波は置き換わったわけではなく、後の波は前の波の技術を部品として組み込んでいます。

&#91;embedded content: 3DGS圧縮研究の4つの波 · 本文各章のまとめ\]

第2波のアンカー型(HAC系)とSOG系は、第4波でもRD性能と互換性のそれぞれの代表として生きています。変わったのは評価の軸で、圧縮率に加えて復号速度、必要な入力、標準との整合が問われるようになっています。

## 技術分類

手法は「どの冗長性を削るか」で10系統に分けられ、実際の最先端手法はこのうち3〜4系統を組み合わせています(例:HAC++はアンカー+マスクによるプルーニング+エントロピー符号化、KISS-GSはプルーニング+2D構造化+画像コーデック)。

| 系統 | 主に削る冗長性 | 中心となる考え方 | 代表手法 | 強み | 弱み |
| --- | --- | --- | --- | --- | --- |
| プルーニング・単純化 | 数 | 重要度スコアや学習マスクで不要なGaussianを削除、近傍をマージ | LightGaussian、PUP 3D-GS、MaskGaussian、GaussianSpa、OMG、Gaussian Herding、REFINE、NanoGS | 描画速度とVRAMも改善 | 単独では数倍〜15倍程度、削りすぎると細部が欠ける |
| 量子化・VQ・SH削減 | 精度、SH | コードブック、混合精度、SH蒸留 | C3DGS、Compact3D、EAGLES、RDO-Gaussian、FlexGaussian、SALVQ、3DTurboQuant | 実装が簡単で他系統と併用できる | 単独での圧縮率に上限 |
| アンカー+エントロピー符号化 | 空間相関 | Scaffold-GSのアンカーに特徴を集約し、ハッシュグリッドや自己回帰で確率を推定して算術符号化 | HAC、ContextGS、HAC++、CAT-3DGS、HEMGS、MoP、LG-HCC、CRP-GS | RD性能が最高 | 符号化・復号が重い、独自形式、浮動小数点差で復号が壊れうる |
| ニューラル場ハイブリッド | 空間相関 | 属性をハッシュグリッド・トライプレーン・MLPで予測 | Compact 3DGS(Lee)、LocoGS、NeuralGS、Smol-GS、TC-GS | 高圧縮で描画も速い | 復号時にネットワーク評価が要る |
| 2D構造化+標準コーデック | 空間相関 | Gaussianを2Dグリッドに並べ、画像・動画として符号化 | SOG、CodecGS、GSICO、KISS-GS、LGSCV、RDCompGS | 既存コーデック、ハードウェア復号、Webで扱える | 並べ替えの質が性能を左右、RD最上位には届きにくい |
| 点群コーデック系 | 位置・属性 | G-PCC/V-PCC、RAHT、グラフフーリエ変換で符号化 | MesonGS、GGSC、HybridGS、RALHE、TSGL | 標準化と相性がよい | 学習型よりRDで劣ることが多い |
| 学習不要・フィードフォワード | (横断) | 学習済み3DGSを再学習なしで圧縮 | FCGS、LocoMoco、LayeredCGS、RaPTGS、POTR、TSGL | 数秒で符号化、学習画像が不要 | per-scene最適化型よりRDで劣る |
| プログレッシブ・LoD | (横断) | 入れ子の層や先頭部分(プレフィックス)で段階的に復号 | LapisGS、GoDe、PCGS、ProGS、SCAR-GS、EvoGS、Matryoshka GS | 帯域適応、プレビュー表示 | 単層の符号化よりやや効率が落ちる |
| 動的シーン(4DGS・FVV) | 時間相関 | 動き補償、残差符号化、変形場、動画コーデック | QUEEN、4DGC、MEGA、D-FCGS、4DGCPro、PackUV、GSCV | 1フレーム0.1MB級 | 長尺・大きな動き・追跡の有無で性能が大きく変わる |
| 生成的復号 | 知覚的冗長性 | 拡散モデルで失われた細部を生成して補う | ExGS、NiFi、GenSplatCodec、GFix | 0.1MB級の超低レート | 忠実度の保証がなく、復号が重い |

## 静的圧縮1:プルーニング・単純化・量子化

Gaussian数を減らす研究は、経験的な重要度スコアから学習マスク、さらに最適輸送・コアセット・ヘッセ行列といった理論的な枠組みへ進みました。2026年の主流は「描画せずに重要度を求める」「再学習なしで統合する」方向です。この系統単独の圧縮率は10〜50倍程度が目安で、100倍を超えるにはエントロピー符号化や2D構造化との併用が要ります。

### 第1世代(2023年末〜2024年):スコア、マスク、ベクトル量子化

- [LightGaussian](https://arxiv.org/abs/2311.17245)(NeurIPS 2024 Spotlight):大域的な重要度でプルーニングし、SHを蒸留してVQをかける。約15倍で200FPS超。
- [Compact 3D Gaussian Representation](https://arxiv.org/abs/2311.13681)(Lee et al., CVPR 2024):学習マスクで削除し、色をハッシュグリッドで表現、形状を残差VQで符号化。
- [C3DGS](https://arxiv.org/abs/2401.02436)(Niedermayr et al., CVPR 2024):感度を考慮したVQと量子化を考慮した学習(QAT)。
- [Compact3D](https://arxiv.org/abs/2311.18159)(ECCV 2024)はK-means VQ、[EAGLES](https://arxiv.org/abs/2312.04564)(ECCV 2024)は量子化した潜在変数、[Papantonakis et al.](https://arxiv.org/abs/2406.17074)(I3D 2024)はプルーニング+適応SH+コードブック。
- 密度制御側でもMini-Splatting(ECCV 2024)やTaming 3DGS(SIGGRAPH Asia 2024)が、Gaussian数の予算を決めて学習する流れを作りました。

### 第2世代(2025年):精密なプルーニングと「最小Gaussian」

- [PUP 3D-GS](https://arxiv.org/abs/2406.10219)(CVPR 2025):ヘッセ行列に基づく感度でプルーニング。同じグループのSpeedy-Splat(CVPR 2025)は描画も高速化。
- [MaskGaussian](https://arxiv.org/abs/2412.20522)(CVPR 2025)は確率的マスク、[GaussianSpa](https://arxiv.org/abs/2411.06019)(CVPR 2025)は最適化とスパース化の交互実行、SteepGS(CVPR 2025)は最急降下法に基づく密度制御。
- [OMG](https://arxiv.org/abs/2503.16924)(NeurIPS 2025):Gaussianの数そのものを最小限に絞り、サブベクトル量子化で属性を表現。従来最良の約半分の容量で600FPS超。
- Gaussian Herding across Pens(NeurIPS 2025 Spotlight):最適輸送による大域的な混合分布の縮約で、10%のGaussianでも画質低下がほぼない。
- [MEGS²](https://arxiv.org/abs/2509.07021)(ICLR 2026):SHを球面ガウスローブに置き換え、ローブ数とプリミティブ数を同時にプルーニング。静的VRAM 50%減、描画時VRAM 40%減。
- [Mobile-GS](https://arxiv.org/abs/2603.11531)(ICLR 2026):ソート不要の描画に、1次SHへの蒸留・ニューラルVQ・寄与度プルーニングを組み合わせたモバイル向け設計。

### 2026年:描画不要・学習不要・理論保証

- [REFINE](https://eccv.ecva.net/virtual/2026/poster/3858)(ECCV 2026):解析的に近似したヘッセ場で重要度を求め、描画パスを不要に。プルーニング計算量を約1/3000、端末遅延を約20倍短縮。CVPR 2026のRAPも描画なしで重要度を予測します。
- [NanoGS](https://eccv.ecva.net/virtual/2026/poster/3359)(ECCV 2026):CPUで動く学習不要の単純化。近傍ペアを質量保存のモーメント一致で1個に統合。[CVT-GS](https://arxiv.org/abs/2609.08730)(2026年9月)は重心ボロノイ分割でセルごとに統合します。
- [Polarized Opacity Prior](https://eccv.ecva.net/virtual/2026/poster/3772)(ECCV 2026):不透明度を0か1に寄せて最初からコンパクトに学習し、早期レイ打ち切りで描画も高速化。
- 理論面では[コアセットによる証明可能なプルーニング](https://arxiv.org/abs/2607.02721)(解像度を固定すれば近似保証が成り立つ)、[MMGS](https://arxiv.org/abs/2605.19304)(最適輸送で10%に集約)、[QIRF](https://arxiv.org/abs/2607.18067)(重なり合う基底の冗長性を一般化固有値分解で除去)、[VEDAL](https://arxiv.org/abs/2606.02346)(変分自由エネルギー、5.2倍で-0.31dB)が登場。
- [GETA-3DGS](https://arxiv.org/abs/2605.02086)はプルーニングと量子化を自動で同時最適化し、目標レートを指定できます。

### 量子化・SH削減の新しい道具

- [SALVQ](https://arxiv.org/abs/2509.13482):アンカー型コーデックの一様スカラー量子化を格子ベクトル量子化に置き換えるだけでRDが改善。
- [EntropyGS](https://arxiv.org/abs/2508.10227):SHのAC成分はラプラス分布、他の属性は混合ガウスで近似でき、単純なパラメトリック符号化で足りると示した。
- [3DTurboQuant](https://arxiv.org/abs/2604.05366)(2026年4月):ランダム回転後の座標が既知のベータ分布に従う性質を使い、データに依存しないLloyd-Max量子化で学習なしに理論下限の2.7倍以内。
- [Observation-Gram](https://arxiv.org/abs/2609.28997)(2026年9月):各Gaussianの観測方向から作るグラム行列を歪み尺度とし、SH次数の削減や量子化を閉形式に。C3DGSに差し替えるだけで微調整前のPSNRが+0.49dB。
- [Non-Uniform Quantisation](https://arxiv.org/abs/2608.28272)(2026年8月):重要度で重み付けした非一様量子化で、MPEGへの寄与を明言。回転の四元数については[一様分布の単位四元数の圧縮](https://arxiv.org/abs/2610.22052)(2026年10月)も出ています。
- 目標サイズに合わせる設計も定着:[FlexGaussian](https://arxiv.org/abs/2507.06671)(ACM MM 2025、学習不要の混合精度)、[SizeGS](https://arxiv.org/abs/2412.05808)、[MesonGS++](https://arxiv.org/abs/2604.26799)(整数計画でビット配分を決定)。

## 静的圧縮2:アンカー型表現とエントロピー符号化

RD性能の最上位は、Scaffold-GSのアンカーに属性を集約し、学習した確率モデルで算術符号化する「HAC系」です。2024年のHACから2026年のCRP-GSまで、改良の焦点は「どの文脈から確率を予測するか」でした。2026年はそれに加え、複雑化した符号化器を「軽く、速く、決定的に」する研究が目立ちます。

### 基本形の確立(2024年)

- **Scaffold-GS**(CVPR 2024):疎なアンカーが特徴ベクトルを持ち、MLPが近傍のGaussianを生成する。圧縮手法ではないが、以後の土台になりました。
- [HAC](https://arxiv.org/abs/2403.14530)(ECCV 2024):アンカーとハッシュグリッドの相互情報を文脈に使い、適応量子化とマスクを組み合わせた。3DGS比で約75倍。
- [ContextGS](https://arxiv.org/abs/2405.20721)(NeurIPS 2024):アンカーを粗→細の階層に分け、既に復号した粗いアンカーから細かいアンカーを自己回帰的に予測。Scaffold-GS比で約15倍。
- [CompGS](https://arxiv.org/abs/2404.09458)(Liu et al., ACM MM 2024):アンカーから周囲のプリミティブを予測し、残差だけを符号化。[RDO-Gaussian](https://arxiv.org/abs/2406.01597)(ECCV 2024)はアンカーを使わない形でRD最適化を導入。

### 文脈モデルの高度化(2025年)

- [HAC++](https://arxiv.org/abs/2501.12255)(IEEE TPAMI 2025年11月):アンカー内部の文脈と適応量子化を追加。データセット平均で3DGS比100倍超、Scaffold-GS比20倍超。
- [CAT-3DGS](https://arxiv.org/abs/2503.00357)(ICLR 2025):主軸に沿った多重解像度トライプレーンをハイパープライアにし、平面上の空間自己回帰とチャネル方向の自己回帰を併用。改良版のCAT-3DGS ProはPCAベースのハイパープライアで学習と復号を高速化。
- [HEMGS](https://arxiv.org/abs/2411.18473):ハイパープライアと自己回帰を組み合わせた混合エントロピーモデルと、1モデルで複数レートを出す予測器。平均で約40%削減。
- [MoP](https://arxiv.org/abs/2505.03310)(ACM MM 2025):複数の軽量MLPの出力をゲートで混ぜる「事前分布の混合」と、要素ごとに粗→細で決める量子化ステップ。
- そのほか、動画符号化の予測を取り入れた空間条件付き予測、解析・合成変換を学習するSHTC、格子VQのSALVQ、TC-GS(ICME 2025)など。

### プラグイン型の改良(2025年後半〜2026年)

- [Plug-and-Play Optimization](https://ojs.aaai.org/index.php/AAAI/article/view/37222)(AAAI 2026):アンカーの分布を標準正規分布に寄せる正則化、確率的プルーニング、高周波の補償ネット。3DGS比80倍超、HAC比でエントロピー符号化効率+20%。
- [SymGS](https://arxiv.org/abs/2511.13264):学習可能な鏡面で左右対称な冗長性を除去。HACに追加してさらに1.66倍(大規模シーンで最大3倍)。
- [Hash Grid Feature Pruning](https://arxiv.org/abs/2512.22882):Gaussianのない空間のハッシュ特徴を削除し、標準化の共通試験条件(CTC)で平均8%のビット削減。
- [Leveraging Learned Image Prior](https://arxiv.org/abs/2510.14705):画像空間の復元ネットワークが出す結果で、圧縮後のGaussianを再調整。既存コーデックに後付けできます。

### 2026年の最先端:より強く、より軽く

- [Smol-GS](https://arxiv.org/abs/2512.00850)(Aalto大):Gaussianごとの抽象的な特徴と八分木由来の位置符号化を学習し、座標は再帰的なボクセル階層で符号化。3DGS.zipリーダーボードではMip-NeRF 360とDeep Blendingで最小サイズ。
- [CRP-GS](https://arxiv.org/abs/2609.23005)(2026年9月):空間的な近さではなく特徴の対応関係でアンカーを親子に組み、親を事前分布にして子を符号化。アンカー型ベースライン比で約30%のビット削減。
- [LG-HCC](https://arxiv.org/abs/2603.28431)(2026年4月):近傍の寄与で弱いアンカーを強いアンカーに統合し、幾何を考慮した畳み込みで階層的にエントロピー符号化。
- [SpeedyGS](https://arxiv.org/abs/2607.12656)(2026年7月、南京大):RD目的で量子化とプルーニングを先に固め、次に幾何を八分木トークン、属性を1次元トークン列として計算量を調整できる局所自己回帰で符号化。最大160倍、学習9倍速、固定長モードで復号遅延はほぼゼロ。
- [COSA-GS](https://arxiv.org/abs/2609.30245)(2026年9月):空間集約をやめてアンカー単位の因果分解に単純化し、QATと整数推論で異なるハードウェア間でもエントロピー復号のビット一致を保証。浮動小数点の差で復号が壊れる問題を正面から扱った代表例です。
- [Voxel-GS](https://arxiv.org/abs/2512.17528):ニューラルなエントロピーモデルを捨て、ラプラス分布のレート代理指標+八分木+ランレングス符号で高い圧縮率と、従来より大幅に速い符号化を実現。
- [パケットロス耐性](https://arxiv.org/abs/2607.17916)(2026年7月):HAC++のビットストリームをアンカー単位でまとめて送り、欠損はハッシュグリッドの事前予測とGNNで補完。

## 静的圧縮3:2D構造化と標準コーデック、点群コーデック系

既存の画像・動画コーデックに載せる流れは、SOG(ECCV 2024)の「Gaussianを2Dグリッドに並べて画像にする」発想から始まり、2026年には業界の配布形式(PlayCanvas SOG)とMPEGの動画ベース符号化の中心になりました。性能を決めるのは並べ替えの質と速さで、重いPLASから軽いMorton順への置き換えが進んでいます。

### 2D構造化+画像・動画コーデック

- [Self-Organizing Gaussians(SOG)](https://arxiv.org/abs/2312.13299)(Fraunhofer HHI、ECCV 2024):並列線形割当ソート(PLAS)と平滑化正則化でGaussianを2Dグリッドに整列させ、属性を画像として符号化。nerfstudioのgsplatも同じ方式を採用しました。
- [PlayCanvasのSOG形式](https://blog.playcanvas.com/playcanvas-open-sources-sog-format-for-gaussian-splatting/)(2025年9月公開):meta.jsonとWebP画像の組。Morton順で前処理なしに読み込め、圧縮もWebGPUだけで動く。400万Gaussianの1GBのPLYが42MBに。
- [CodecGS](https://openaccess.thecvf.com/content/ICCV2025/html/Lee_Compression_of_3D_Gaussian_Splatting_with_Optimized_Feature_Planes_and_ICCV_2025_paper.html)(Fraunhofer HHI、ICCV 2025):属性をトライプレーンの特徴平面で予測し、その平面を16bitのYUV形式にして標準の動画コーデックで符号化。周波数領域のエントロピーモデルとチャネル別ビット配分でRDを詰めた。
- [GSICO](https://arxiv.org/abs/2601.14510)(リスボン大IST、2026年1月):学習済みの3DGSとScaffold-GSを再学習なしで圧縮。256個ずつK-meansで群にして16×16ブロックに割り当て、最近傍ソートで並べ、SHはYUVに変換して色差の高次成分を捨て、JPEG XLで符号化。平均20.2倍。
- [KISS-GS](https://arxiv.org/abs/2608.26948)(Fraunhofer HHI、ECCV 2026):(1) GaussianPOPとGaussianSpaを合わせたプルーニングで15.7倍、(2) SOGを拡張しDC色を8bit画像、残りをソート済みコードブックにしてWebPで6.6倍、(3) 48通りある等価な共分散表現から近傍に最も近いものを選んで回転を粗く量子化、(4) 任意の微調整でさらに2.2倍。合計でMip-NeRF 360で228倍、T&Tで319倍、ブラウザの画像デコーダだけで復号できます。
- [LGSCV](https://arxiv.org/abs/2512.11186)(Qi Yang、Van der Auwera、Zhu Li、DCC 2026):3D→ブロック単位2Dの2段Morton走査、SHのPCA(45→約12チャネル)、小ブロック内だけのMiniPLASでHEVC符号化。2Dマップ生成は約1秒(PLASは15〜35秒)で、MPEGデータ上でGSCodec Studioのアンカーより20%超のRD改善。
- [Dual-phase Morton sorting](https://arxiv.org/abs/2609.29041)(2026年9月):MPEGが進める投影型の動画符号化(HEVC/VVC)向けに、並べ替えを高速かつ高相関にする。
- [RDCompGS](https://arxiv.org/abs/2610.19538)(2026年10月):画像コーデックの符号量を微分可能に推定して学習に組み込み、「同じ画質でも符号量が違う」問題を解消。BD-rateでHEVC系比-37.84%、JPEG XL系比-49.31%。同月には「Codec-Compatible Learned Compression」(arXiv 2610.26920)も公開されています。
- 復号側への配慮も進みました。[GPUテクスチャ圧縮の利用](https://arxiv.org/abs/2607.14513)(2026年7月)はSH係数をGPUがハードウェアで並列復号できる形式で持ち、ランダムアクセスを保ちます。[AtlasLC](https://arxiv.org/abs/2607.26525)(2026年7月)はXR向けの物体単位アセットを学習不要でコーデック対応のアトラスに詰めます。

### 点群コーデック・変換符号化系

- [MesonGS](https://arxiv.org/abs/2409.09756)(ECCV 2024):学習後に重要度で削り、位置を八分木、属性をRAHT変換、高次SHをVQで符号化する事後圧縮の先駆け。2026年4月に目標サイズへ自動調整する[MesonGS++](https://arxiv.org/abs/2604.26799)が続きました。
- [GGSC](https://arxiv.org/abs/2407.14197)(2024年7月):グラフ信号処理で高周波を落とし、中心座標をG-PCCで符号化。最初期の「従来型」GSコーデックで、品質評価用データセットも同時に公開。[HGSC](https://arxiv.org/abs/2411.06976)(ICASSP 2025)は階層的な発展形。
- [HybridGS](https://arxiv.org/abs/2505.01938)(ICML 2025):コンパクトな明示的3DGSを生成し、標準の点群エンコーダで標準ビットストリームにする。レート制御付きで、符号化・復号が大幅に速い。
- [RALHE](https://arxiv.org/abs/2510.22812)(南カリフォルニア大・Dolby、2025年10月):学習型画像コーデックCool-Chic/C3の「過学習した潜在表現」を八分木上に適用。位置はG-PCCで可逆符号化し、1MB以下で最大+2dB。
- [TSGL](https://arxiv.org/abs/2609.38635)(2026年9月):学習済みモデルだけからブロックごとのグラフを教師–生徒学習で推定し、グラフフーリエ変換で符号化。27〜33倍でPSNR低下0.6dB未満。
- [GSCodec Studio](https://arxiv.org/abs/2506.01822)(浙江大、2025年6月)の分析では、属性を圧縮した後は位置情報が全体の40%超を占めます。幾何(位置)の符号化が次のボトルネックだという認識が、点群コーデックの再評価につながっています。

## 静的圧縮4:学習不要の事後圧縮とフィードフォワード圧縮

2025年以降に最も伸びたのは、学習済みの3DGSを学習画像も再学習もなしに数秒〜数分で圧縮する系統です。配布済みアセットの変換やプラットフォーム側の一括処理に向いており、争点はper-scene最適化型とのRD差をどこまで縮められるかです。ECCV 2026のLayeredCGSは、事後の蒸留を併用すれば大半のper-scene最適化型を上回ると報告しており、差は縮まりつつあります。

### フィードフォワード型(学習済みネットワークの1回の推論で符号化)

- [FCGS](https://arxiv.org/abs/2410.08017)(ICLR 2025):最初のフィードフォワード型3DGSコーデック。属性ごとに異なるエントロピー制約の経路を割り当て、Gaussian間・Gaussian内の文脈モデルで20倍超。圧縮時間を分単位から秒単位に短縮。
- [LocoMoco](https://arxiv.org/abs/2512.00877)(香港科技大・TeleAI、2025年12月):Morton順に並べた1,024個の窓で注意機構による変換を行い、空間とチャネルの自己回帰エントロピーモデルで符号化。位置はG-PCCで可逆。FCGS比でBD-rate約-10%。
- [LayeredCGS/RecastGS](https://eccv.ecva.net/virtual/2026/poster/4180)(ECCV 2026):学習済みシーンを層構造に組み替え、SAMで指定した関心領域(ROI)だけ画質を上げられる。FCGS比BD-rate -35%、同程度のビットでROIのPSNRが最大+2dB。内訳は、本文([PDF](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/4837.pdf))のアブレーション(Mip-NeRF 360)によると、学習画像で計算した重要度の順にGaussianを層に分けること(下のレートの点は下の層だけ)が-30.07%で、前の層を読む文脈モデルがさらに8.06%、位置の符号化がさらに1.25%。DL3DVのtestでは測っていない。
- 動的シーン版のD-FCGS(AAAI 2026)、生成モデルと組み合わせたExGS・GenSplatCodecは後の章で扱います。

### 学習不要の事後圧縮(training-free/post-training)

- [FlexGaussian](https://arxiv.org/abs/2507.06671)(ACM MM 2025):混合精度量子化と属性別プルーニングを再学習なしで組み合わせ、端末の制約に合わせて圧縮率を変えられる。
- [POTR](https://arxiv.org/abs/2601.14821)(2026年1月):改造したラスタライザで全Gaussianの「除去したときの影響」を一度に計算し、他の事後プルーニングより2〜4倍少ない数に。SH係数を学習なしで再計算してAC成分の疎性を70%から97%に高め、推論も1.5〜2倍速い。
- [RaPTGS](https://eccv.ecva.net/virtual/2026/poster/5498)(ECCV 2026):最適化済みのパラメータだけを入力に、カメラに依存しない重要度で削り、学習不要の補正、SHのVQ、空間的な並べ替えとエントロピー符号化で平均約30倍。
- [辞書学習による事後圧縮](https://arxiv.org/abs/2605.30396)(2026年5月):既存モデルを変えずに3DGSで3.95倍、3DGS-MCMCで3.10倍、PixelGSで4.55倍。描画も23〜25%速くなる。
- 前章のGSICO、KISS-GS(基本パイプライン)、TSGL、MesonGS++、および単純化系のNanoGS・CVT-GSもこの系統に入ります。[Observation-Gram](https://arxiv.org/abs/2609.28997)はカメラ姿勢だけで歪みを評価でき、学習画像を使わない構成でGSICOより15%小さいと報告しています。

### 必要な入力で見た位置づけ

「圧縮に何が必要か」で用途が決まります。学習画像とカメラが必要なper-scene型は最高のRD性能を出せますが、配布済みのアセットには使えません。カメラ姿勢だけ使う型(Observation-Gramなど)、モデルだけで動く型(RaPTGS、GSICO、TSGL、FCGS系)へ行くほど、適用範囲は広く処理は速くなります。2026年の論文はこの「入力の少なさ」を明示的に売りにする傾向があります。

## ベンチマーク比較

条件をそろえた公開比較では、Mip-NeRF 360でSmol-GSが5.86MB・PSNR 27.76dBと、元の3DGS(734MB・27.21dB)を約125分の1のサイズで上回ります。学習エントロピー符号化系(HAC、ContextGS、HEMGS、HAC++、Smol-GS)が5〜23MBの領域で上位を占め、学習不要のGSICOやフィードフォワードのFCGSはその下に位置します。

&#91;embedded content: 3DGS.zipリーダーボード(w-m/3dgs-compression-survey、results/MipNeRF360.csv)の圧縮手法 · 2026年10月21日取得\]

他の2データセットでも順位はほぼ同じです(各手法の低レート設定、同じリーダーボードの値)。

| 手法 | T&T サイズ(MB) | T&T PSNR(dB) | Deep Blending サイズ(MB) | Deep Blending PSNR(dB) |
| --- | --- | --- | --- | --- |
| Smol-GS(base) | 4.78 | 24.25 | 2.86 | 30.12 |
| HAC++(low) | 5.43 | 24.22 | 3.05 | 30.16 |
| HEMGS(low) | 6.03 | 24.42 | 2.99 | 30.24 |
| HAC(low) | 8.49 | 24.04 | 4.56 | 29.98 |
| ContextGS(low) | 9.90 | 24.12 | 3.65 | 30.09 |
| GSICO(low) | 9.07 | 23.94 | 5.81 | 30.10 |
| CodecGS | 7.83 | 23.63 | 9.05 | 29.81 |
| FCGS(low) | 18.76 | 23.48 | 30.11 | 29.27 |
| Scaffold-GS | 87 | 23.96 | 66 | 30.21 |
| 3DGS(元) | 411 | 23.14 | 676 | 29.41 |

リーダーボードには著者がシーンごとの結果を公開した手法しか載らないため、KISS-GS(Mip-NeRF 360で228倍を報告)、SpeedyGS(最大160倍)、OMG、LocoGS、CAT-3DGS、MoP、CRP-GSなどは含まれていません。これらは論文ごとに比較条件が異なるため、倍率の数字だけで上の図に重ねることはできません。

## プログレッシブ・LoD・可変レート・ストリーミング

1本のビットストリームを帯域や端末に合わせて切り出す設計は、2024年のLapisGS・PRoGSから2026年のEvoGS・PLEDGEまで急速に洗練されました。これはMPEGの要件(画質・LoD・属性サブセットでのスケーラビリティ、空間・時間のランダムアクセス)とそのまま対応しています。

### プログレッシブ符号化(粗→細のビットストリーム)

- [LapisGS](https://arxiv.org/abs/2408.14823)(3DV 2025)は累積する層で適応ストリーミング、[PRoGS](https://arxiv.org/abs/2409.01761)(WACV 2025)は重要度順の段階描画、[GoDe](https://arxiv.org/abs/2501.13558)は既存手法に後付けできる階層化でLoDとスケーラブル圧縮を両立。
- [PCGS](https://ojs.aaai.org/index.php/AAAI/article/view/37304)(AAAI 2026):アンカーを段階的に追加するマスクと、量子化ステップを段階的に細かくする量子化を組み合わせ、前の層の値で次の層の確率を予測。非プログレッシブの最先端と同等の効率。
- [SCAR-GS](https://arxiv.org/abs/2601.04348)(2026年1月)は残差ベクトル量子化とハッシュグリッド誘導の自己回帰モデル、[ProGS](https://arxiv.org/abs/2603.09703)(2026年3月)は八分木の階層間の相互情報を使うプログレッシブ符号化。
- [Iterative Gaussian Synopsis](https://arxiv.org/abs/2604.11685)(2026年4月):学習済みシーンから入れ子の粗い層を作る。論文ではMip-NeRF 360の最も細かい層で90MB(LapisGSは1,740MB)。
- [EvoGS](https://arxiv.org/abs/2606.07179)(2026年6月):層を独立に積む代わりに、ウェーブレット風の親子精緻化で層を連続させる「進化木」。層間の重複を65%超から25%未満に減らし、転送量を最大2.4分の1、VRAMを最大5.5分の1に。
- [PLEDGE](https://arxiv.org/abs/2610.17605)(2026年10月):学習不要で、画面上の位置ずれ・フットプリントの変形・視点依存色・不透明度の4つの許容誤差をユーザーが指定し、ビットストリームのどの先頭部分にも誤差上限を保証する。
- 関心領域で切り出すLayeredCGS(ECCV 2026)、圧縮と同時に意味的な分割も扱う[CSGaussian](https://arxiv.org/abs/2601.12814)など、スケーラビリティの軸も増えています。

### 1つのモデルで描画コストを変える(連続LoD・プレフィックス)

- Octree-GS(TPAMI 2025)は八分木のLoD構造を持つアンカー、FlexGS(CVPR 2025)は目標サイズを入力するだけで再学習なしに部分集合を選ぶ弾性推論。
- CLoD-GS(ICLR 2026)はGaussianごとに距離で不透明度を減衰させる連続LoD。[Matryoshka GS](https://arxiv.org/abs/2603.19234)(ECCV 2026)は不透明度順に並べた先頭k個がそのまま使えるよう学習し、全体では3DGS-MCMCと同等、5〜10%でも構造が保たれる。
- 大規模シーンでは、[Cesium](https://cesium.com/blog/2026/04/27/3d-gaussian-splats-lod/)が3D Tilesを索引にglTFのスプラットを階層LoDで配信しています(1.1億スプラット、約3.7km²の例)。

### 可変レートとストリーミングシステム

- 目標レートへの適合:HEMGSの可変レート予測器、[RAVE](https://arxiv.org/abs/2512.07052)(再学習なしで上下限の間の任意のレートを補間)、SizeGS、MesonGS++、GETA-3DGS。
- 配信システム:[GSStream](https://arxiv.org/abs/2603.09718)(複数ユーザーの視点予測と強化学習によるビットレート適応)、[MoQSplat](https://arxiv.org/abs/2609.18624)(Media over QUICでのプログレッシブ配信)、[TIGAS](https://arxiv.org/abs/2605.08699)(HTTP/3上で描画をサーバーに任せる薄型クライアント)、[顕著性に基づくタイル分割とメタ学習ABR](https://arxiv.org/abs/2507.14454)。
- 伝送路の誤りへの耐性([パケットロス耐性](https://arxiv.org/abs/2607.17916))も、2026年に初めて本格的に扱われました。

## 動的シーン(4DGS・自由視点映像)の圧縮

動的シーンは2026年の主戦場です。[MPEG第155回会合の報告](https://multimediacommunication.blogspot.com/2026/07/mpeg-news-report-from-155th-meeting.html)も、単一フレームの圧縮は概ね解決済みで、残る大きな利得は時間方向の符号化にあるとまとめています。研究は「オンライン配信」「シーケンス全体の4DGS」「動画コーデック転用」「最適化不要」の4方向に分かれ、2026年は後の2つが伸びています。

| 手法 | 方向 | 発表 | 報告値 | 要点 |
| --- | --- | --- | --- | --- |
| [GSCV](https://arxiv.org/abs/2610.07795) | 動画コーデック | arXiv 2026年10月 | MPEGの動画ベース・点群アンカーを上回る | 追跡のない系列でもInter-PLASでフレーム間の相関を確保 |
| [TETRIS-4DGS](https://arxiv.org/abs/2610.14663) | 事後圧縮+コーデック | arXiv 2026年10月 | 数秒で40倍超 | 重要度別の量子化と動きを考慮した2Dパッキング |
| [Robust, Estimator-Agnostic](https://arxiv.org/abs/2609.25633)(Ballé ら) | 静的コーデック流用 | arXiv 2026年9月 | 追跡ありの系列でBD-rate -42.0〜-71.8% | 複数フレームに時刻番号を付けて束ね、既存の静的コーデックに通す |
| [TSOG](https://arxiv.org/abs/2607.28049)(Xiaomi) | 2D画像形式 | arXiv 2026年7月 | PLY列比で90%超削減 | SOG形式に時間軸を追加 |
| [PD-4DGS](https://arxiv.org/abs/2605.11427) | プログレッシブ | arXiv 2026年5月 | DASH/HLS互換の3層 | 静的骨格・大域変形・局所補正を独立に送る |
| [Layered 4D-Rotor GS](https://cvpr.thecvf.com/virtual/2026/poster/36256) | 4DGS+量子化 | CVPR 2026 | 最大22.3倍、RTX 3090で500FPS超 | 時間層とバケットで必要な部分だけ読み込む |
| [PackUV](https://openaccess.thecvf.com/content/CVPR2026/html/Rai_PackUV_Packed_Gaussian_UV_Maps_for_4D_Volumetric_Video_CVPR_2026_paper.html) | UVアトラス+動画コーデック | CVPR 2026 | 最長30分の系列 | HEVC/FFV1互換、50台超のカメラによるPackUV-2Bデータセット |
| [D-FCGS](https://arxiv.org/abs/2507.05859) | フィードフォワード | AAAI 2026 | 0.09〜0.18MB/フレーム | 制御点の動きをI/Pフレーム構造で符号化、最適化不要 |
| [4DGCPro](https://arxiv.org/abs/2509.17513) | プログレッシブ | NeurIPS 2025 | 1本のビットストリームでモバイル実時間復号 | 動き適応のグルーピングと層ごとのRD学習 |
| [ComGS](https://arxiv.org/abs/2505.16533) | オンライン | NeurIPS 2025 | 3DGStream比159倍超、QUEEN比約14倍 | 疎なキーポイントの動きを周囲に伝播 |
| [RD4DGS](https://arxiv.org/abs/2507.17336) | 4DGS+RD | NeurIPS 2025 | Ex4DGS比 最大91倍 | 軌跡をウェーブレット変換して時間的な滑らかさを利用 |
| MEGA | 4DGS | ICCV 2025 | 4DGS比 125倍(N3V)・190倍(Technicolor) | SHを廃しDC色+共有のAC色予測器、エントロピー制約付き変形 |
| [GIFStream](https://arxiv.org/abs/2505.07539) | 特徴ストリーム | CVPR 2025 | 30Mbps、RTX 4090で実時間 | 時間依存の特徴ストリームを時空間で圧縮 |
| [4DGC](https://arxiv.org/abs/2503.18421) | オンライン | CVPR 2025 | 可変ビットレート | 動きグリッド+補償用Gaussian、RD同時最適化 |
| iFVC | オンライン | AAAI 2025 | 0.1MB/フレーム、120FPS | 2値の変換キャッシュ、1フレーム13秒で学習 |
| [QUEEN](https://arxiv.org/abs/2412.04469)(NVIDIA) | オンライン | NeurIPS 2024 | 最小0.7MB/フレーム、約350FPS | 属性残差を量子化・疎化 |
| V³ | 2D動画 | SIGGRAPH Asia 2024 | モバイルでハードウェア復号 | 2Dに並べたGaussianを動画コーデックで配信 |
| [3DGStream](https://arxiv.org/abs/2403.01444) | オンライン | CVPR 2024 | 約7.7MB/フレーム | 比較の基準になったオンラインFVV |

### 2026年に見えてきた論点

- **追跡の有無(trackedness)**:フレーム間でGaussianが対応づいている系列は時間圧縮が効くが、フレームごとに独立推定した系列ではほぼ効かない(Ballé らは、追跡なしの系列では-3.5〜+5.0%と報告)。MPEGのI-3DGSも「全フレームで点数と順序が同じ」系列を前提にしており、GSCVのInter-PLASのように追跡なしの系列を扱う工夫が増えています。
- **長尺化**:10秒未満のクリップが中心だった段階から、Layered 4D-Rotor GS、PackUV(最長30分)、ClipGStream(CVPR 2026)へ。
- **フレーム内とフレーム間の分担**:オンライン系は[QuARC-GS](https://arxiv.org/abs/2608.18285)・[HPC](https://arxiv.org/abs/2602.00671)のように正準フレーム+残差に、4DGS系は[OMG4](https://arxiv.org/abs/2510.03857)・[P-4DGS](https://arxiv.org/abs/2510.10030)・TED-4DGS(WACV 2026)・[CC-4DGS](https://arxiv.org/abs/2609.02184)・[SAGA](https://arxiv.org/abs/2609.33969)のように、動画符号化のイントラ/インター予測を4Dアンカーに持ち込む設計に収束しつつあります。
- **人物中心の専用コーデック**:背景は3DGSで1回だけ送り、人物はアバターとSMPLの姿勢パラメータで送る[GauMVC](https://cvpr.thecvf.com/virtual/2026/poster/38995)(CVPR 2026)、1フレーム94パラメータの[事前分布ガイド型](https://arxiv.org/abs/2510.10492)、層構造の[HGC-Avatar](https://arxiv.org/abs/2510.16463)など。
- **システム化**:[GS-NFS](https://arxiv.org/abs/2606.05650)はGPU並列化で既存手法より1〜2桁速くフルフレームレートで符号化・復号し、[ResStreamGS](https://arxiv.org/abs/2610.21121)はV³を拡張して静的なGaussianをGOPごとに再利用します。

## 生成モデルの活用と特徴量の符号化

1シーン1MB未満の超低レートでは、失われた高周波を「復元」するのではなく拡散モデルで「生成」する方向が2025年秋から本格化しました。また、画像から直接3DGSを推論するフィードフォワード3DGSでは、生成後のGaussianではなく中間特徴を符号化する方が約10倍効率的だと示されています。

### 拡散モデルによる生成的な復号

- [ExGS](https://arxiv.org/abs/2509.24758)(2025年9月):再最適化なしの大胆なプルーニングで骨格だけを残し、拡散モデル(軽量VAE、1ステップ)で欠けた領域を埋めつつ見える画素も補正。354.77MBのモデルを3.31MBへ(100倍超)。
- [NiFi](https://arxiv.org/abs/2602.04549)(ミュンヘン工科大ほか、2026年):圧縮で生じたアーティファクトを認識して直す1ステップ蒸留の拡散モデル。0.1MBまでの超低レートで知覚品質の最高水準を報告し、知覚的に同等な品質で3DGS比1000倍を目標に掲げる。
- [GenSplatCodec](https://arxiv.org/abs/2607.24403)(2026年7月):フィードフォワード型のコーデックで、コンパクトな構造ストリームと軽い参照外観ストリームを送り、幾何に誘導された1ステップ生成で復号。後処理として生成を分離すると多視点の一貫性が崩れる、という問題への答えです。
- [GFix](https://arxiv.org/abs/2511.06953)(2025年11月):GSベースの動画コーデック向けの1ステップ拡散による画質向上器。変調LoRAで適応の差分自体を小さく送る。
- 生成を使わない復元としては、画像空間の復元ネットで圧縮後のGaussianを再調整する[Learned Image Prior](https://arxiv.org/abs/2510.14705)(2025年10月)があります。

残る課題は3つです。視点を動かしたときの一貫性、PSNRなど忠実度の指標が下がる点(知覚品質とのトレードオフ)、そして閲覧側で拡散モデルを動かす復号コストです。

### フィードフォワード3DGSでの特徴量符号化

- 画素ごとにGaussianを出すフィードフォワード3DGSは冗長です。[ZipSplat](https://arxiv.org/abs/2606.05102)(トークンのクラスタリングで約6分の1)、[顕著性誘導の統合](https://arxiv.org/abs/2608.10712)(1/20)、[CompactSplat](https://arxiv.org/abs/2610.13177)、CVPR 2026のEcoSplat・SparseSplatなどが、出力するGaussian自体を減らします。入力側では[ZPressor](https://arxiv.org/abs/2505.23734)(NeurIPS 2025)が多視点入力を情報ボトルネックで圧縮します。
- [TinySplat](https://arxiv.org/abs/2506.09479)(2025年6月)はフィードフォワードでコンパクトな表現を直接生成する最初期の試み。
- [CodecSplat](https://arxiv.org/abs/2605.25563)(2026年5月):Gaussian生成に使う中間の2D特徴をエントロピー符号化して送る。DL3DVで1シーン20〜108KiB(PSNR 23.6〜26.4dB)、RealEstate10Kで3.4〜12.5KiBで、生成したGaussianを圧縮するより約10倍小さい。
- 同じ考え方で、2段階でフィードバックをかける[FeCoSplat](https://arxiv.org/abs/2609.33330)(2026年9月)、多視点特徴をRD学習で符号化する[MFGS](https://arxiv.org/abs/2610.20590)(2026年10月)が続いています。
- [DSGS](https://arxiv.org/abs/2605.17002)(2026年5月)はさらに一歩進め、没入型映像で圧縮したアトラス画像だけを送り、受信側のフィードフォワード3DGSで再構成します。非可逆圧縮が低域通過フィルタとして働き、予測がかえって安定するという意外な結果も報告しています。

## 品質評価とベンチマーク基盤

圧縮後の3DGSには浮遊物(フローター)、表面の散乱、ポッピングといった固有の歪みが出ますが、PSNR/SSIM/LPIPSはそれを十分に捉えないことが2025〜2026年の主観評価研究で繰り返し示されました。MPEG第155回会合の報告でも、現在の試験条件(視点軌跡に沿った描画画像のPSNR/SSIM/LPIPS)は脆い代用指標と評され、JPEG(WG1)が品質指標の検討に加わっています。

| データセット・指標 | 発表 | 規模 | 要点 |
| --- | --- | --- | --- |
| [GS-PQM](https://arxiv.org/abs/2610.00195) | arXiv 2026年9月 | 指標 | 描画せずGaussianのパラメータ領域で歪みを測るフルリファレンス指標。25の画像・動画・点群指標を上回る |
| [3DGS-IEval-15K+/3DGSI-Assessor](https://arxiv.org/abs/2608.03279) | arXiv 2026年8月 | 15,200画像、MOS 45,600件 | 総合・幾何・色の3軸で採点。大規模マルチモーダルモデルによる評価器 |
| [GScomp-QA](https://arxiv.org/abs/2605.26880) | arXiv 2026年5月 | 動画331本、13シーン、9手法、被験者20人 | 未圧縮モデルの描画を参照にして圧縮の歪みだけを分離。18の客観指標はGS特有の歪みを捉えきれない |
| [3DGS-QA](https://ojs.aaai.org/index.php/AAAI/article/view/37928) | AAAI 2026 | 劣化モデル225個、15物体 | 画像を描画せずGaussianから直接予測する無参照指標 |
| [3DGS-VBench](https://arxiv.org/abs/2508.07038) | arXiv 2025年8月 | 圧縮モデル660個、11シーン、6手法、被験者50人 | 圧縮3DGSの動画品質評価 |
| [3DGS-IEval-15K](https://arxiv.org/abs/2506.14642) | arXiv 2025年6月 | 15,200画像、10シーン、6手法 | 圧縮3DGS向けの最初の大規模な画像品質データセット |
| [GGSC](https://arxiv.org/abs/2407.14197) | arXiv 2024年7月 | 初期の小規模な主観評価 | 従来型コーデックの歪み特性を示した最初期のベンチマーク |

### 比較のための基盤

- [3DGS.zipリーダーボード](https://w-m.github.io/3dgs-compression-survey/):著者がシーンごとの結果をCSVで公開し、3DGSの評価慣例(Mip-NeRF 360は9シーン、長辺1600px、8枚に1枚をテスト)で揃えて比較する。2026年7月にGSICOが追加されるなど更新が続いています。
- [GSCodec Studio](https://arxiv.org/abs/2506.01822)(浙江大):静的・動的GSの再構成・圧縮・描画をモジュールで組み替えられる枠組み。MPEGのデータでの比較でもアンカーとして使われています。
- [Splatwizard](https://arxiv.org/abs/2512.24742)(2025年12月):RD、描画速度、メモリ、メッシュの面取り距離まで自動で測るツールキット。
- [M³ISR](https://arxiv.org/abs/2608.22465)(2026年8月):6視点1080pの合成ベンチマーク(25シーン)で、フィードフォワード圧縮の評価トラックを含む。
- 動的では、PackUV-2B(50台超のカメラ、100系列)のような長尺の多視点データが整い始めました。MPEGも動的なI-3DGS素材を募集しています(標準化の章)。

## 標準化と業界フォーマット

標準化は2つの層で進んでいます。符号化そのものはMPEGのGaussian Splat Coding(GSC)が探索段階にあり、格納形式はKhronosのglTF拡張とOpenUSDが2026年に整いました。実運用ではPlayCanvasのSOGとNianticのSPZが事実上の配布形式です。業界形式の圧縮率(PLY比で10〜25倍程度)と研究の100倍超との差を、復号の軽さを保ったまま埋めることがMPEGの課題です。

### MPEG Gaussian Splat Coding(GSC)

| 時期 | 出来事 | 内容 |
| --- | --- | --- |
| 2026年10月19〜23日 | 第156回会合(杭州) | 本調査時点で開催中、結果は未公表 |
| 2026年10月15日 | [動的テスト素材の提出締切](https://radiancefields.com/mpeg-calls-for-dynamic-gaussian-splat-test-material-ahead-of-a-coding-call-for-proposals) | CfP準備のため動的I-3DGS素材を募集。人物など物体中心とスポーツ・舞台などのシーン(25/30fps、5秒以上)、静的は100万〜1億スプラットの大規模シーンを優先 |
| 2026年7月 | [第155回会合(ジュネーブ)](https://multimediacommunication.blogspot.com/2026/07/mpeg-news-report-from-155th-meeting.html) | ユースケース文書(WG2 N531)を確定し29件に。入力寄書83件、共同探索実験9件。JVETのコーデックトラックに5提案、JPEGが品質指標で参加。V-PCC/G-PCCの改訂(GS4/GS5)は参照ソフトと適合性試験へ |
| 2026年4月27日〜5月1日 | [第154回会合(サンタ・エウラリア)](https://records.sigmm.org/mpeg-column-154th-mpeg-meeting/) | INRIA形式のまま対称に符号化するI-3DGSと、学習型の別表現を許すA-3DGSの2トラックで要件を整理。軽量プロファイル案(2024/25年のモバイルで実時間、実行時メモリ2GB以内、同時動画デコーダ4本まで) |
| 2026年1月19〜23日 | [第153回会合(オンライン)](https://records.sigmm.org/mpeg-column-153rd-mpeg-meeting/) | 探索段階。[四元数を3成分に正規化する手法で合意、GPU専用の寄書にはCPU版を要求](https://ofinno.com/standards-readout/gaussian-splat-coding-exploration-advances-as-next-gen-video-coding-timeline-takes-shape/)。[V-PCC改訂のGSプロファイルがCDAM、G-PCCのGSプロファイルがWD段階](https://mpeg.expert/gsc/index.html) |

- **要件の骨子**(第154回):非可逆・可逆、可変ビットレート、空間・時間のランダムアクセス、画質・LoD・属性サブセットでのスケーラブル復号、誤り耐性。第155回では、カバー画像付きの静的アセット(非対応端末は画像を表示)と、HTTP適応ストリーミングで配る動的スプラットトラックがユースケースに加わりました。
- **2つの道筋**:短期は既存の点群規格(V-PCC=ISO/IEC 23090-5、G-PCC=23090-9)にGSプロファイルを追加し、長期はWG4・WG7・JVETの共同探索で専用ツール(量子化、並べ替え、予測、時間方向の符号化)を評価する。
- **研究への影響**:論文側でも、MPEGの共通試験条件(CTC)で評価したハッシュグリッドの剪定(-8%)、MPEGへの寄与を明言した非一様量子化、MPEGのアンカーと比較するLGSCV・GSCV・Dual-phase Mortonなど、標準化を意識した研究が2025年末から増えています。
- **CfPの時期**:第155回の時点でも発行日は未定です。同時期にJVETが進める次世代動画符号化のCfP(提案締切2027年1月)とは別の手続きです。

### 格納形式と配布形式

| 形式 | 主体 | 状況(2026年10月) | 圧縮の扱い |
| --- | --- | --- | --- |
| [glTF `KHR_gaussian_splatting`](https://radiancefields.com/platforms/the-khronos-group) | Khronos | 2026年2月にリリース候補、9月3日に批准 | 基本拡張は非圧縮。圧縮は入れ子の拡張に委ね、`KHR_gaussian_splatting_compression_spz_2`がドラフト。非対応の描画系は点群として表示できる |
| SPZ | Niantic Spatial | glTF圧縮拡張の中核 | 量子化+gzipでPLY比最大約90%削減。SPZ 2.0.0で回転を正規化四元数として符号化([Cesium](https://cesium.com/blog/2026/04/27/3d-gaussian-splats-lod/)) |
| [SOG](https://blog.playcanvas.com/playcanvas-open-sources-sog-format-for-gaussian-splatting/) | PlayCanvas | 2025年9月にオープンソース化 | WebP画像+meta.json。1GBのPLYが42MBに。SOGS(2025年5月採用)の後継 |
| [OpenUSD 26.03](https://radiancefields.com/openusd-26.03-adds-native-gaussian-splat-support) | AOUSD | 2026年2月末に公開 | `UsdVolParticleField3DGaussianSplat`スキーマを追加。圧縮の規定はまだない |
| 3D Tiles+glTF | Cesium | 2026年3〜4月に対応 | スプラットのタイルを階層LoDで配信、SPZを採用 |

研究側では、SOGに時間軸を加えた[TSOG](https://arxiv.org/abs/2607.28049)(Xiaomi、2026年7月)のように、既存の配布形式を拡張する提案も出ています。

## 2026年の主要トレンドと未解決課題

2026年の動きは8つの流れにまとめられ、共通点は「圧縮率の競争」から「実際に配って使える」ことへの重心移動です。静的シーンの圧縮率は改良幅が数十%単位に小さくなり(CRP-GSでアンカー型比約-30%、SymGSでHAC比1.66倍)、評価の軸が復号速度・互換性・適用範囲へ広がっています。

### 8つの流れ

1. **単純化と高速復号**:複雑化した文脈モデルの見直し。SpeedyGS(固定長モードで復号遅延ほぼゼロ)、Voxel-GS(ニューラルなエントロピーモデル不要)、KISS-GS(「単純さ」を掲げ画像コーデックのみ)、COSA-GS(整数推論でビット一致)。
2. **入力不要化**:学習画像もカメラも要らない事後圧縮・フィードフォワード圧縮(FCGS系、LayeredCGS、RaPTGS、TSGL、GSICO、POTR)。
3. **既存コーデックとハードウェアへの適合**:RDCompGS、LGSCV、Dual-phase Morton、GPUテクスチャ圧縮、PackUV・TSOG・GSCV。MPEGの動画ベースの道筋とも重なります。
4. **動的シーンの本格化**:追跡の有無への対処、長尺化(30分級)、プログレッシブ化(PD-4DGS、4DGCPro)、最適化不要化(D-FCGS、推定器非依存の手法)。
5. **生成的復号**:ExGS、NiFi、GenSplatCodec、GFix。超低レートで知覚品質を取りにいく。
6. **フィードフォワード3DGSの符号化**:Gaussianではなく中間特徴を送る(CodecSplat、FeCoSplat、MFGS)、受信側で3D化する(DSGS)。
7. **スケーラブル配信**:PCGS、EvoGS、PLEDGE、Matryoshka GSに、Media over QUICやHTTP/3を使う配信システム、パケットロス耐性が加わった。
8. **評価と標準化の整備**:主観評価データセットとGS専用指標、MPEG GSCのCfP準備、glTF拡張の批准。

周辺では、言語・意味特徴を持つ3DGSの圧縮([CoSAG](https://arxiv.org/abs/2607.10237)、LightSplat)、圧縮に耐える電子透かし(CompMarkGS:ICLR 2026、Robust3DGSW:CVPR 2026、[BitC-3DGS](https://arxiv.org/abs/2605.29583))、専用アクセラレータ([28nmで1080p・129FPS](https://arxiv.org/abs/2604.10223)、圧縮込みで51.6倍)、科学データへの応用([ParticleGS](https://arxiv.org/abs/2607.22956):2.81億粒子を65倍)、SLAMのメモリ削減など、圧縮技術の応用先も広がっています。

### 未解決の課題

- **評価指標**:フローターやポッピングなどGS特有の歪み、視点依存の歪み、時間方向のちらつきを測る指標が定まっていない。標準化の最大の未決事項でもあります。
- **決定性と相互運用性**:学習型エントロピーモデルは浮動小数点の差で復号が壊れうる。独自形式が多く、復号器の計算量と圧縮率のバランスも未整理です。
- **幾何(位置)の符号化**:属性を圧縮すると位置が全体の40%超を占める。点群コーデックとの統合が鍵になります。
- **追跡のない動的系列**:フレームごとに独立推定したGaussianの時間圧縮は、まだほとんど効かない。
- **汎化**:フィードフォワード型は学習時と異なる再構成手法の出力に弱い(D-FCGS自身が限界として明記)。
- **生成的復号の保証**:忠実度、多視点の一貫性、閲覧側の計算コスト。
- **大規模シーン**:10億プリミティブ級の学習(TideGS、ICML 2026)が現実になり、LoD・ストリーミング・圧縮を一体で設計する必要がある。
- **比較の公平性**:3DGS比とScaffold-GS比の混在、復号時間やシーン別結果の未公開、コード未公開の論文が少なくありません。

## 用途別の手法選択ガイド

最初に決めるべきは「圧縮時に学習画像を使えるか」「復号側に何を求めるか(既存コーデック、描画速度、段階表示)」の2点で、これで候補の系統はほぼ絞れます。

| 用途・制約 | まず検討する系統 | 候補 | 注意点 |
| --- | --- | --- | --- |
| 最大の圧縮率(シーンごとに学習できる) | アンカー+エントロピー符号化 | HAC++、Smol-GS、CRP-GS、SpeedyGS | 復号に時間がかかり独自形式。浮動小数点の決定性はCOSA-GSを参照 |
| Webや既存ビューアで配りたい | 2D構造化+画像コーデック、業界形式 | SOG(PlayCanvas)、glTF+SPZ、KISS-GS、GSICO | 圧縮率は研究の最上位より下がる |
| 学習画像のない配布済みアセット | 事後圧縮、フィードフォワード | FCGS、LayeredCGS、RaPTGS、TSGL、GSICO、NanoGS | per-scene型よりRDで劣る |
| 描画速度とVRAMも削りたい(モバイル、XR) | コンパクション+軽い色表現 | OMG、MEGS²、Mobile-GS、REFINE、Matryoshka GS | 圧縮だけでは描画コストは下がらない |
| 帯域が変動する配信 | プログレッシブ・可変レート | PCGS、EvoGS、PLEDGE、RAVE | 単層の符号化よりやや効率が落ちる |
| 動的シーンのオンライン配信 | 残差符号化・動き補償 | QUEEN、ComGS、QuARC-GS、D-FCGS | 追跡の有無と長尺での誤差蓄積 |
| 動的シーンを既存の動画基盤で配信 | 2D化+動画コーデック | GIFStream、PackUV、TSOG、GSCV、ResStreamGS | 並べ替えの時間的な一貫性 |
| 1シーン1MB未満の超低レート | 生成的復号 | NiFi、ExGS、GenSplatCodec | 忠実度の保証がなく、復号が重い |
| 画像から直接3DGSを作るパイプライン | 中間特徴の符号化 | CodecSplat、FeCoSplat、MFGS、ZipSplat | 受信側に生成モデルが要る |
| 標準準拠や長期保存 | 点群コーデック、標準形式 | HybridGS、V-PCC/G-PCCのGSプロファイル、glTF+SPZ | MPEG GSC本体の仕様は未確定 |

## 付録:主要論文一覧

本文で触れた論文を中心に、2023年末〜2026年10月の主要な論文を新しい順に並べました。会議名のないものはarXivの公開月です。

| 発表 | 手法 | 系統 | 要点 |
| --- | --- | --- | --- |
| arXiv 2026-10 | [RDCompGS](https://arxiv.org/abs/2610.19538) | 2Dコーデック | 画像コーデックの符号量を学習に組み込むRD最適化 |
| arXiv 2026-10 | [GSCV](https://arxiv.org/abs/2610.07795) | 動的 | 追跡のない系列をInter-PLASで動画化 |
| arXiv 2026-10 | [TETRIS-4DGS](https://arxiv.org/abs/2610.14663) | 動的・事後圧縮 | 4DGSを数秒で40倍超 |
| arXiv 2026-10 | [PLEDGE](https://arxiv.org/abs/2610.17605) | プログレッシブ | 誤差上限を保証する学習不要コーデック |
| arXiv 2026-10 | [MFGS](https://arxiv.org/abs/2610.20590) | FF特徴符号化 | 多視点特徴をRD学習で符号化 |
| arXiv 2026-10 | [ResStreamGS](https://arxiv.org/abs/2610.21121) | 動的 | 安定したGaussianをGOP単位で再利用 |
| arXiv 2026-09 | [COSA-GS](https://arxiv.org/abs/2609.30245) | エントロピー | 整数推論でビット一致の復号 |
| arXiv 2026-09 | [CRP-GS](https://arxiv.org/abs/2609.23005) | エントロピー | 特徴対応による親子アンカー、約-30% |
| arXiv 2026-09 | [Robust, Estimator-Agnostic](https://arxiv.org/abs/2609.25633) | 動的 | 時刻番号付きで束ねて静的コーデックへ |
| arXiv 2026-09 | [TSGL](https://arxiv.org/abs/2609.38635) | 点群・変換、事後圧縮 | 教師–生徒グラフ+GFT、27〜33倍 |
| arXiv 2026-09 | [Observation-Gram](https://arxiv.org/abs/2609.28997) | 量子化 | 観測グラム行列による歪み尺度 |
| arXiv 2026-09 | [Dual-phase Morton](https://arxiv.org/abs/2609.29041) | 2Dコーデック | 投影型動画符号化のための並べ替え |
| arXiv 2026-09 | [SAGA](https://arxiv.org/abs/2609.33969) | 動的 | 疎な4Dアンカーによるボリュメトリック映像コーデック |
| arXiv 2026-09 | [FeCoSplat](https://arxiv.org/abs/2609.33330) | FF特徴符号化 | フィードバック付きの2段階特徴圧縮 |
| arXiv 2026-09 | [GS-PQM](https://arxiv.org/abs/2610.00195) | 評価 | パラメータ領域の品質指標 |
| arXiv 2026-09 | [CC-4DGS](https://arxiv.org/abs/2609.02184) | 動的 | 計算型の変形場で変形部を1〜3MBに |
| arXiv 2026-09 | [CVT-GS](https://arxiv.org/abs/2609.08730) | コンパクション | 重心ボロノイ分割による事後単純化 |
| arXiv 2026-09 | [MoQSplat](https://arxiv.org/abs/2609.18624) | 配信 | Media over QUICでのプログレッシブ配信 |
| NeurIPS 2026 | [PGMS](https://neurips.cc/virtual/2026/poster/148213) | 階層・プラグイン | ピラミッド型の混合中心に目標圧縮率で容量配分 |
| ECCV 2026 | [KISS-GS](https://arxiv.org/abs/2608.26948) | 2Dコーデック | 単純な画像ベース構成で228倍 |
| ECCV 2026 | [RaPTGS](https://eccv.ecva.net/virtual/2026/poster/5498) | 事後圧縮 | パラメータだけで約30倍 |
| ECCV 2026 | [RecastGS/LayeredCGS](https://eccv.ecva.net/virtual/2026/poster/4180) | FF圧縮・スケーラブル | ROI可変、FCGS比BD-rate -35% |
| ECCV 2026 | [NanoGS](https://eccv.ecva.net/virtual/2026/poster/3359) | コンパクション | CPUで動く学習不要の統合 |
| ECCV 2026 | [REFINE](https://eccv.ecva.net/virtual/2026/poster/3858) | コンパクション | 描画不要の重要度、計算量約1/3000 |
| ECCV 2026 | [Polarized Opacity Prior](https://eccv.ecva.net/virtual/2026/poster/3772) | コンパクション | 不透明度を0/1に寄せて最初からコンパクトに |
| ECCV 2026 | [Matryoshka GS](https://arxiv.org/abs/2603.19234) | LoD | 不透明度順のプレフィックスで連続LoD |
| ECCV 2026 | InstGS | コンパクション | 共有テンプレートによるインスタンス化 |
| ECCV 2026 | PointSplat | コンパクション | 人物中心の予測によるコンパクト化 |
| arXiv 2026-08 | [Non-Uniform Quantisation](https://arxiv.org/abs/2608.28272) | 量子化 | MPEGへの寄与を想定した非一様量子化 |
| arXiv 2026-08 | [QuARC-GS](https://arxiv.org/abs/2608.18285) | 動的 | 量子化アンカー残差によるオンライン符号化 |
| arXiv 2026-08 | [3DGSI-Assessor](https://arxiv.org/abs/2608.03279) | 評価 | 15,200画像、3軸のMOS |
| arXiv 2026-08 | [M³ISR](https://arxiv.org/abs/2608.22465) | 評価 | FF圧縮トラックを含む合成ベンチマーク |
| arXiv 2026-08 | [ACA-GS](https://arxiv.org/abs/2608.04581) | 動的 | アンカーごとの容量を適応配分 |
| arXiv 2026-07 | [SpeedyGS](https://arxiv.org/abs/2607.12656) | エントロピー | 2段階最適化、最大160倍、高速復号 |
| arXiv 2026-07 | [GPUテクスチャ符号化](https://arxiv.org/abs/2607.14513) | 2Dコーデック | GPUがハードウェア復号できる形式でSHを圧縮 |
| arXiv 2026-07 | [GenSplatCodec](https://arxiv.org/abs/2607.24403) | 生成 | 幾何に誘導された1ステップ生成復号 |
| arXiv 2026-07 | [AtlasLC](https://arxiv.org/abs/2607.26525) | 事後圧縮 | 物体単位のコーデック対応アトラス |
| arXiv 2026-07 | [TSOG](https://arxiv.org/abs/2607.28049) | 動的・形式 | SOG形式に時間軸を追加 |
| arXiv 2026-07 | [パケットロス耐性](https://arxiv.org/abs/2607.17916) | 配信 | アンカー単位の梱包+GNNによる補完 |
| arXiv 2026-07 | [コアセットによるプルーニング](https://arxiv.org/abs/2607.02721) | コンパクション | 近似保証のあるプルーニング |
| arXiv 2026-07 | [QIRF](https://arxiv.org/abs/2607.18067) | コンパクション | 非直交な基底の冗長性を除去 |
| arXiv 2026-07 | [CoSAG](https://arxiv.org/abs/2607.10237) | 意味特徴 | 言語・意味場を学習不要でRD符号化 |
| CVPR 2026 | [Layered 4D-Rotor GS](https://cvpr.thecvf.com/virtual/2026/poster/36256) | 動的 | 長尺向け、最大22.3倍 |
| CVPR 2026 | [PackUV](https://openaccess.thecvf.com/content/CVPR2026/html/Rai_PackUV_Packed_Gaussian_UV_Maps_for_4D_Volumetric_Video_CVPR_2026_paper.html) | 動的 | UVアトラスで動画コーデック互換 |
| CVPR 2026 | [GauMVC](https://cvpr.thecvf.com/virtual/2026/poster/38995) | 動的(人物) | 背景3DGS+アバター+姿勢パラメータ |
| CVPR 2026 | GS² | コンパクション | グラフで空間分布を最適化 |
| CVPR 2026 | Prune Wisely, Reconstruct Sharply | コンパクション | 適応プルーニング+DoGプリミティブ |
| CVPR 2026 | RAP | コンパクション | 描画なしで重要度を予測 |
| CVPR 2026 | Compact Proxy Anchors | アンカー | 任意解像度に対応するコンパクトなアンカー |
| CVPR 2026 | SpeeDe3DGS | 動的 | 時間感度によるプルーニング |
| CVPR 2026 | ClipGStream | 動的 | 任意長の多視点動的シーン |
| CVPR 2026 | MoRGS | 動的 | ストリーミング向けの動き推論 |
| CVPR 2026 | Robust3DGSW | 透かし | 量子化に耐える電子透かし |
| arXiv 2026-06 | [EvoGS](https://arxiv.org/abs/2606.07179) | プログレッシブ | 連続した層の進化木 |
| arXiv 2026-06 | [ZipSplat](https://arxiv.org/abs/2606.05102) | FFコンパクト化 | トークン集約でGaussianを約6分の1に |
| arXiv 2026-06 | [GS-NFS](https://arxiv.org/abs/2606.05650) | 動的・配信 | GPU並列化でフルフレームレート符号化 |
| arXiv 2026-06 | [VEDAL](https://arxiv.org/abs/2606.02346) | コンパクション | 変分自由エネルギーによるプルーニング |
| arXiv 2026-05 | [CodecSplat](https://arxiv.org/abs/2605.25563) | FF特徴符号化 | 1シーン約3〜108KiB |
| arXiv 2026-05 | [GScomp-QA](https://arxiv.org/abs/2605.26880) | 評価 | 圧縮GSの主観評価データセット |
| arXiv 2026-05 | [PD-4DGS](https://arxiv.org/abs/2605.11427) | 動的・プログレッシブ | DASH/HLS互換の3層構造 |
| arXiv 2026-05 | [DSGS](https://arxiv.org/abs/2605.17002) | 配信 | 受信側でフィードフォワード3DGSを再構成 |
| arXiv 2026-05 | [MMGS](https://arxiv.org/abs/2605.19304) | コンパクション | 最適輸送による集約で10%に |
| arXiv 2026-05 | [GETA-3DGS](https://arxiv.org/abs/2605.02086) | 量子化・プルーニング | 両者の自動同時最適化 |
| arXiv 2026-05 | [辞書学習による圧縮](https://arxiv.org/abs/2605.30396) | 事後圧縮 | 再学習なしで約4倍、描画も高速化 |
| ICLR 2026 | [MEGS²](https://arxiv.org/abs/2509.07021) | コンパクション | 球面ガウス+統一プルーニング |
| ICLR 2026 | [Mobile-GS](https://arxiv.org/abs/2603.11531) | コンパクション | モバイル向けの総合設計 |
| ICLR 2026 | CLoD-GS | LoD | 距離依存の不透明度による連続LoD |
| ICLR 2026 | [CompMarkGS](https://arxiv.org/abs/2503.12836) | 透かし | 圧縮に耐える電子透かし |
| arXiv 2026-04 | [LG-HCC](https://arxiv.org/abs/2603.28431) | エントロピー | 局所幾何を考慮した階層文脈 |
| arXiv 2026-04 | [3DTurboQuant](https://arxiv.org/abs/2604.05366) | 量子化 | データ非依存で準最適な量子化 |
| arXiv 2026-04 | [MesonGS++](https://arxiv.org/abs/2604.26799) | 事後圧縮 | 目標サイズへの自動調整 |
| arXiv 2026-04 | [Iterative Gaussian Synopsis](https://arxiv.org/abs/2604.11685) | プログレッシブ | 学習済みシーンから入れ子の粗い層 |
| arXiv 2026-04 | [3DGSアクセラレータ](https://arxiv.org/abs/2604.10223) | ハードウェア | 28nm、1080pで129FPS |
| arXiv 2026-03 | [ProGS](https://arxiv.org/abs/2603.09703) | プログレッシブ | 八分木によるプログレッシブ符号化 |
| arXiv 2026-03 | [GSStream](https://arxiv.org/abs/2603.09718) | 配信 | 視点予測+強化学習によるビットレート適応 |
| WACV 2026 | [TED-4DGS](https://arxiv.org/abs/2512.05446) | 動的 | 時間活性化+埋め込み型変形のRD最適化 |
| WACV 2026 | SafeguardGS | コンパクション | シーン破綻を避けるプルーニング |
| DCC 2026 | [LGSCV](https://arxiv.org/abs/2512.11186) | 2Dコーデック | 2段Morton+MiniPLAS、HEVC |
| AAAI 2026 | [PCGS](https://ojs.aaai.org/index.php/AAAI/article/view/37304) | プログレッシブ | 数と精度の両方を段階化 |
| AAAI 2026 | [D-FCGS](https://arxiv.org/abs/2507.05859) | 動的・FF | 最適化不要の動的圧縮 |
| AAAI 2026 | [Plug-and-Play Optimization](https://ojs.aaai.org/index.php/AAAI/article/view/37222) | エントロピー | 分布正則化+確率的プルーニング |
| AAAI 2026 | [NeuralGS](https://arxiv.org/abs/2503.23162) | ニューラル場 | 元の3DGSをMLPで表現 |
| AAAI 2026 | [3DGS-QA](https://ojs.aaai.org/index.php/AAAI/article/view/37928) | 評価 | 主観データセット+無参照指標 |
| arXiv 2026-02 | [NiFi](https://arxiv.org/abs/2602.04549) | 生成 | 0.1MBまでの拡散による復元 |
| arXiv 2026-01 | [GSICO](https://arxiv.org/abs/2601.14510) | 2Dコーデック・事後圧縮 | JPEG XLで平均20.2倍 |
| arXiv 2026-01 | [POTR](https://arxiv.org/abs/2601.14821) | 事後圧縮 | 除去の影響を一括計算 |
| arXiv 2026-01 | [SCAR-GS](https://arxiv.org/abs/2601.04348) | プログレッシブ | 残差VQ+自己回帰 |
| arXiv 2026-01 | [CSGaussian](https://arxiv.org/abs/2601.12814) | プログレッシブ | 圧縮と分割の同時RD最適化 |
| arXiv 2026-01 | [HPC](https://arxiv.org/abs/2602.00671) | 動的 | 階層的な点ベース潜在表現 |
| arXiv 2025-12 | [LocoMoco](https://arxiv.org/abs/2512.00877) | FF圧縮 | 長文脈モデル、FCGS比約-10% |
| arXiv 2025-12 | [Smol-GS](https://arxiv.org/abs/2512.00850) | ニューラル場・エントロピー | 八分木由来の位置符号化 |
| arXiv 2025-12 | [SUCCESS-GS](https://arxiv.org/abs/2512.07197) | サーベイ | 静的・動的の統一サーベイ |
| arXiv 2025-12 | [Voxel-GS](https://arxiv.org/abs/2512.17528) | エントロピー | ランレングス符号で高速 |
| arXiv 2025-12 | [RAVE](https://arxiv.org/abs/2512.07052) | 可変レート | 再学習なしで任意レート |
| arXiv 2025-12 | [Hash Grid Feature Pruning](https://arxiv.org/abs/2512.22882) | エントロピー | CTCでビット-8% |
| arXiv 2025-12 | [Splatwizard](https://arxiv.org/abs/2512.24742) | 評価 | 圧縮ベンチマークのツールキット |
| arXiv 2025-12 | [AirGS](https://arxiv.org/abs/2512.20943) | 動的・配信 | 多チャネル2D化+整数計画による配信 |
| arXiv 2025-11 | [SymGS](https://arxiv.org/abs/2511.13264) | エントロピー拡張 | 鏡面対称の冗長性除去 |
| arXiv 2025-11 | [GFix](https://arxiv.org/abs/2511.06953) | 生成 | GS動画コーデックの拡散による強調 |
| arXiv 2025-11 | [StreamSTGS](https://arxiv.org/abs/2511.06046) | 動的 | 画像+動画で配信、ABR対応 |
| TPAMI 2025 | [HAC++](https://arxiv.org/abs/2501.12255) | エントロピー | 3DGS比100倍超 |
| NeurIPS 2025 | [OMG](https://arxiv.org/abs/2503.16924) | コンパクション | 最小Gaussian+サブベクトル量子化 |
| NeurIPS 2025 | Gaussian Herding across Pens | コンパクション | 最適輸送による大域的な縮約 |
| NeurIPS 2025 | [4DGCPro](https://arxiv.org/abs/2509.17513) | 動的・プログレッシブ | モバイルでの実時間復号 |
| NeurIPS 2025 | [ComGS](https://arxiv.org/abs/2505.16533) | 動的 | キーポイント駆動の動き |
| NeurIPS 2025 | [RD4DGS](https://arxiv.org/abs/2507.17336) | 動的 | ウェーブレット軌跡、最大91倍 |
| NeurIPS 2025 | [ZPressor](https://arxiv.org/abs/2505.23734) | FF | 入力視点の情報ボトルネック圧縮 |
| NeurIPS 2025 | 4DGS-1K | 動的 | プルーニングで1000FPS超 |
| arXiv 2025-10 | [OMG4](https://arxiv.org/abs/2510.03857) | 動的 | 4D版の最小Gaussian |
| arXiv 2025-10 | [P-4DGS](https://arxiv.org/abs/2510.10030) | 動的 | イントラ/インター予測、90倍 |
| arXiv 2025-10 | [RALHE](https://arxiv.org/abs/2510.22812) | 点群・変換 | 八分木上の過学習潜在表現 |
| arXiv 2025-10 | [Learned Image Prior](https://arxiv.org/abs/2510.14705) | 復元 | 画像復元で圧縮後のGaussianを再調整 |
| arXiv 2025-10 | [HGC-Avatar](https://arxiv.org/abs/2510.16463) | 動的(人物) | 層構造のアバター圧縮 |
| ICCV 2025 | [CodecGS](https://openaccess.thecvf.com/content/ICCV2025/html/Lee_Compression_of_3D_Gaussian_Splatting_with_Optimized_Feature_Planes_and_ICCV_2025_paper.html) | 2Dコーデック | 特徴平面+標準の動画コーデック |
| ICCV 2025 | MEGA | 動的 | 4DGS比125〜190倍 |
| ACM MM 2025 | [MoP](https://arxiv.org/abs/2505.03310) | エントロピー | 事前分布の混合 |
| ACM MM 2025 | [FlexGaussian](https://arxiv.org/abs/2507.06671) | 事後圧縮 | 学習不要の混合精度 |
| arXiv 2025-09 | [ExGS](https://arxiv.org/abs/2509.24758) | 生成 | プルーニング+拡散で100倍超 |
| arXiv 2025-09 | [SALVQ](https://arxiv.org/abs/2509.13482) | 量子化 | 格子ベクトル量子化 |
| ICIP 2025 | Adaptive Voxelization for Transform Coding | 点群・変換 | 変換符号化のための適応ボクセル化 |
| arXiv 2025-08 | [EntropyGS](https://arxiv.org/abs/2508.10227) | エントロピー | 属性分布のパラメトリック符号化 |
| arXiv 2025-08 | [3DGS-VBench](https://arxiv.org/abs/2508.07038) | 評価 | 圧縮3DGSの動画品質ベンチマーク |
| ICML 2025 | [HybridGS](https://arxiv.org/abs/2505.01938) | 点群コーデック | 標準の点群エンコーダで出力 |
| ICME 2025 | [TC-GS](https://arxiv.org/abs/2503.20221) | ニューラル場 | トライプレーンで属性を表現 |
| arXiv 2025-06 | [GSCodec Studio](https://arxiv.org/abs/2506.01822) | 基盤 | 静的・動的コーデックの枠組み |
| arXiv 2025-06 | [TinySplat](https://arxiv.org/abs/2506.09479) | FF | コンパクト表現を直接生成 |
| arXiv 2025-06 | [3DGS-IEval-15K](https://arxiv.org/abs/2506.14642) | 評価 | 圧縮3DGS向け初の大規模IQA |
| CVPR 2025 | [4DGC](https://arxiv.org/abs/2503.18421) | 動的 | レートを考慮した4D圧縮 |
| CVPR 2025 | [GIFStream](https://arxiv.org/abs/2505.07539) | 動的 | 特徴ストリーム、30Mbps |
| CVPR 2025 | [PUP 3D-GS](https://arxiv.org/abs/2406.10219) | コンパクション | ヘッセ行列による感度 |
| CVPR 2025 | [MaskGaussian](https://arxiv.org/abs/2412.20522) | コンパクション | 確率的マスク |
| CVPR 2025 | [GaussianSpa](https://arxiv.org/abs/2411.06019) | コンパクション | 最適化とスパース化の交互実行 |
| CVPR 2025 | SteepGS | コンパクション | 最急降下法による密度制御 |
| CVPR 2025 | FlexGS | LoD | 目標サイズを指定する弾性推論 |
| CVPR 2025 | Speedy-Splat | コンパクション | 疎な画素と疎なプリミティブ |
| ICLR 2025 | [FCGS](https://arxiv.org/abs/2410.08017) | FF圧縮 | 最初のフィードフォワード型コーデック |
| ICLR 2025 | [LocoGS](https://arxiv.org/abs/2501.05757) | ニューラル場 | 局所的な一貫性を使い54.6〜96.6倍 |
| ICLR 2025 | [CAT-3DGS](https://arxiv.org/abs/2503.00357) | エントロピー | 文脈適応トライプレーン |
| ICLR 2025 | Lightweight Predictive 3D Gaussian Splats | 階層 | 親だけ保存する木構造で20倍 |
| ICLR 2025 | Swift4D | 動的 | 静的/動的の分離、最小30MB |
| ICASSP 2025 | [HGSC](https://arxiv.org/abs/2411.06976) | 点群・変換 | 階層的な従来型コーデック |
| AAAI 2025 | iFVC | 動的 | 1フレーム0.1MB |
| WACV 2025 | [ELMGS](https://arxiv.org/abs/2410.23213) | コンパクション・量子化 | 反復プルーニングと量子化 |
| WACV 2025 | [PRoGS](https://arxiv.org/abs/2409.01761) | プログレッシブ | 重要度順の段階描画 |
| 3DV 2025 | [LapisGS](https://arxiv.org/abs/2408.14823) | プログレッシブ | 層状の適応ストリーミング |
| CGF 2025 | [3DGS.zip](https://arxiv.org/abs/2407.09510) | サーベイ | 圧縮サーベイ+リーダーボード |
| arXiv 2025-02 | [Ali et al.](https://arxiv.org/abs/2502.19457) | サーベイ | 構造化/非構造化の分類 |
| arXiv 2025-01 | [GoDe](https://arxiv.org/abs/2501.13558) | プログレッシブ | 既存手法に後付けする階層化 |
| TPAMI 2025 | Octree-GS | LoD | 八分木LoDのアンカー |
| NeurIPS 2024 | [LightGaussian](https://arxiv.org/abs/2311.17245) | コンパクション・量子化 | 15倍、200FPS超 |
| NeurIPS 2024 | [ContextGS](https://arxiv.org/abs/2405.20721) | エントロピー | アンカー階層の自己回帰 |
| NeurIPS 2024 | [QUEEN](https://arxiv.org/abs/2412.04469) | 動的 | 残差の量子化・疎化 |
| SIGGRAPH Asia 2024 | V³ | 動的 | 2D動画化でモバイル再生 |
| SIGGRAPH Asia 2024 | Taming 3DGS | コンパクション | 予算付きの密度制御 |
| BMVC 2024 | [Trimming the Fat](https://arxiv.org/abs/2406.18214) | コンパクション | 勾配ベースのプルーニング |
| ACM MM 2024 | [CompGS(Liu et al.)](https://arxiv.org/abs/2404.09458) | エントロピー | アンカー+残差予測 |
| ECCV 2024 | [HAC](https://arxiv.org/abs/2403.14530) | エントロピー | ハッシュグリッド文脈 |
| ECCV 2024 | [SOG](https://arxiv.org/abs/2312.13299) | 2Dコーデック | 2Dグリッドへの整列 |
| ECCV 2024 | [Compact3D](https://arxiv.org/abs/2311.18159) | 量子化 | K-means VQ |
| ECCV 2024 | [EAGLES](https://arxiv.org/abs/2312.04564) | 量子化 | 量子化した潜在変数 |
| ECCV 2024 | [RDO-Gaussian](https://arxiv.org/abs/2406.01597) | エントロピー | エンドツーエンドのRD最適化 |
| ECCV 2024 | [MesonGS](https://arxiv.org/abs/2409.09756) | 事後圧縮 | 八分木+RAHT |
| ECCV 2024 | Mini-Splatting | コンパクション | Gaussian数を制約した表現 |
| I3D 2024 | [Papantonakis et al.](https://arxiv.org/abs/2406.17074) | コンパクション・量子化 | プルーニング+適応SH |
| CVPR 2024 | [Compact 3DGS(Lee et al.)](https://arxiv.org/abs/2311.13681) | コンパクション・ニューラル場 | 学習マスク+ハッシュ色 |
| CVPR 2024 | [C3DGS](https://arxiv.org/abs/2401.02436) | 量子化 | 感度を考慮したVQ |
| CVPR 2024 | Scaffold-GS | アンカー | アンカー型表現の基盤 |
| CVPR 2024 | [3DGStream](https://arxiv.org/abs/2403.01444) | 動的 | オンラインFVVの基準 |

## 出典

本文と表の論文名のリンクは各論文のarXiv・会議ページです。以下は調査の土台にした資料です(2026年10月21日に確認)。

**サーベイ・リーダーボード**

- [3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods(arXiv v5)](https://arxiv.org/html/2407.09510v5)と[リーダーボードのデータ(GitHub)](https://github.com/w-m/3dgs-compression-survey)
- [Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions](https://ar5iv.labs.arxiv.org/html/2502.19457)
- [SUCCESS-GS(arXiv)](https://www.alphaxiv.org/abs/2512.07197)と[Awesome-Efficient-GS(2026年10月15日更新)](https://github.com/CMLab-Korea/Awesome-Efficient-GS)
- [A Survey on Compression and Quality Assessment Techniques for 3DGS(MLMC 2025)](https://scholars.ln.edu.hk/en/publications/a-survey-on-compression-and-quality-assessment-techniques-for-3d-/)

**論文リスト・データ**

- [arxcompass:Gaussian Splatting月別arXivリスト(2023年8月〜2026年10月)](https://github.com/arxcompass/arxcompass.github.io)
- [Paper Copilot paperlists(ICLR・ICML・NeurIPS・CVPR・ICCV・AAAI・WACV・3DV・SIGGRAPH)](https://github.com/papercopilot/paperlists)
- [ECCV 2026 Paper Explorer](https://github.com/gisbi-kim/eccv2026-explorer)、[CVPR 2026論文リスト(52CV)](https://github.com/52CV/CVPR-2026-Papers)
- [Learned-Image-Video-Compression](https://github.com/cshw2021/Learned-Image-Video-Compression)、[awesome-3D-gaussian-splatting](https://github.com/MrNeRF/awesome-3D-gaussian-splatting)

**標準化・業界**

- [ISO/IEC MPEG-I Gaussian Splat Coding(mpeg.expert)](https://mpeg.expert/gsc/index.html)
- MPEGコラム:[第153回](https://records.sigmm.org/mpeg-column-153rd-mpeg-meeting/)、[第154回](https://records.sigmm.org/mpeg-column-154th-mpeg-meeting/)、[第155回の報告](https://multimediacommunication.blogspot.com/2026/07/mpeg-news-report-from-155th-meeting.html)、[RWTH Aachen:第155回ジュネーブ会合](https://www.ient.rwth-aachen.de/cms/news/166/764/MPEGJVET-155-Meeting-in-Geneva/)
- [MPEGの動的Gaussian Splatテスト素材募集](https://radiancefields.com/mpeg-calls-for-dynamic-gaussian-splat-test-material-ahead-of-a-coding-call-for-proposals)、[Ofinno Standards Readout(第153回)](https://ofinno.com/standards-readout/gaussian-splat-coding-exploration-advances-as-next-gen-video-coding-timeline-takes-shape/)
- [KHR\_gaussian\_splatting の状況](https://radiancefields.com/platforms/the-khronos-group)、[Cesium:3D Tilesによる階層LoDのスプラット配信](https://cesium.com/blog/2026/04/27/3d-gaussian-splats-lod/)
- [PlayCanvas:SOG形式のオープンソース化](https://blog.playcanvas.com/playcanvas-open-sources-sog-format-for-gaussian-splatting/)、[OpenUSD 26.03のGaussian Splat対応](https://radiancefields.com/openusd-26.03-adds-native-gaussian-splat-support)

**個別の確認に使った主なページ**

- [KISS-GSの解説(Radiance Fields)](https://radiancefields.com/kiss-gs-compresses-3dgs-scenes-228x-from-738-mb-to-3.5-mb)、[HAC++の書誌(Monash)](https://research.monash.edu/en/publications/hac-towards-100x-compression-of-3d-gaussian-splatting/)、[PGMS(NeurIPS 2026)](https://neurips.cc/virtual/2026/poster/148213)
- arXiv 2610.26920(Codec-Compatible Learned Compression for 3DGS)は本文ページがアクセス制限で読めず、タイトルのみ扱いました。
