# E077：FCGSの共有の4つ目の成分に、部分ごとのToken（送る副情報）を足すと、ビットは減るか。辞書の形は、Tokenと組んだときに効くか（H-B）

- 作成：2026-12-14 23:03（目的・arm・規則・判定基準は、どのrunも回す前に固定） / 状態：事前登録
- 位置付け：
  - [E075](E075_fcgs_scene_adaptation_room.md)の読み方（事前に固定）は、FMの上で「SかTの正味の減りが、どれかのstreamで0.5%以上」なら、H-B（[外部レビュー（12-14）](../reviews/2026-12-14_external_review_roadmap.txt)の仮説、Scene Token）を事前登録する、と決めていた。「Tが効くなら、Tokenは4つ目の成分の入力に入れる」。E075の結果は、このノートの「経過」の最初に書く。
  - [E074](E074_fcgs_geo_context.md)の第2段の3つの分岐のうち2つも、H-Bに進む。ここでは、E069の問い合わせ（3つのstream）の上でH-Bを確かめる。E074の第2段でH74-Cが成り立てば、geoのVMの問い合わせの上のTokenは、E074の分岐として別に登録する。
  - [E069](E069_fcgs_dictionary.md)の分岐のうち、devの結果から見込みが高い「H69-Dが成り立たず、H69-Eが成り立つ」は、「共有と固有の混合」に進む。Tokenは、部分ごとの固有の部分で、4つ目の成分は共有の部分である。E069のtestの結果は、まだ見ていない。
  - 関係する研究（12-14、要旨の範囲で確かめた）：
    - 学んだ符号器を1つのデータに合わせ、その更新を副情報として送る（[van Rozendaalら、ICLR 2021](https://arxiv.org/abs/2101.08687)、[動画への応用](https://arxiv.org/abs/2111.10302)）。送るモデルの更新の費用を数える。
    - 変換は変えずに、符号化の分布だけを入力ごとに合わせて送る（[Ulhaq・Bajić 2024](https://arxiv.org/abs/2406.13059)）。
    - 3DGSでは、[HEMGS](https://arxiv.org/abs/2411.18473)のハイパープライアが、シーンに依らない情報とシーン固有の情報を併せ持つ（シーンごとに最適化する方式）。
    - FCGSのような1回で圧縮する方式に、部分ごとのTokenを送って共有の確率モデルを条件づける形は、短い検索では見つからなかった。
  - 情報理論の注意（レビュー5.2）：Tokenは送る副情報なので、そのビットを必ず数える。H(Z | C) + H(Y | C, Z) = H(Y | C)なので、減るのは、有限の容量の共有モデルがシーンのずれを表しきれていない分だけである。
  - 辞書の主張（レビュー5.3）：Tokenを持つ辞書（T3）が、Tokenを持つMLP（T2）と乱数で固定した辞書（T4）の両方に勝つこと。Tokenで辞書の項目の選び方が変わるなら、辞書の形が効く余地がある。
- 問い：(1) 部分ごとのTokenは、副情報のビットを引いても、主な記号のビットを減らすか。(2) Tokenを使うように学ぶと、学ばずに足すTokenより減るか。(3) Tokenと組んだとき、辞書の形は、同じ大きさのMLPと乱数で固定した表に勝つか。

## 方法

### arm（[`gsclab.fcgs_token`](../../src/gsclab/fcgs_token.py)、[`gsclab.fcgs_token_train`](../../src/gsclab/fcgs_token_train.py)）

| arm | 中身 | 学ぶか | Tokenの数（streamと部分ごと） |
|---|---|---|---|
| FM | E069のFM（Tokenなし） | E069の80,000回 | 0 |
| FMpT / FDpT / FDrpT | E069のFM / FD / FDr（80,000回）の4つ目の成分の最初の層の出力に、Tokenをそのまま足す（E075の調整T） | 学ばない | 256 |
| FMt / FDt / FDrt | E069のFM / FD / FDrの形に、Tokenの入力を足す（学んだ射影 32 → 256で、最初の層の出力に足す） | 80,000回 | 32 |

- 学び方（t arm）：E069と同じ（[`configs/fcgs/e077.yaml`](../../configs/fcgs/e077.yaml)。480の学びのシーン、12部分のbuffer（各部分の行の12.5%）、1回16,384個、Adam 1e-4から1/100へのcosine、clip 1、80,000回）。同じseedのarmは、同じ部分と行を引く（E069と同じ乱数の使い方）。
  - 学びのシーンの部分ごとに、streamごとのTokenを1つ持つ（0から。SparseAdam、学習率1e-2で一定）。Tokenは、その部分がbufferにいる間に、ネットワークと一緒に学ぶ。
  - 射影は、nn.Linearの初期値から始める（0にしない。Tokenが0から勾配を受けるため）。4つ目の成分の他のパラメータは、E069の同じseedのarmと同じ初期値である。
- Tokenの送り方（どのarmでも同じ。評価・dev・試しのすべて）：
  - 符号器は、部分とstreamごとに、部分の行から8,192行を引き（乱数はシーンの番号・部分・seedから決める）、ネットワークを固定して、Tokenだけを0からAdam（学習率1e-2）で100回合わせる。
  - 送るのは、Tokenの最大の大きさ（float16、16ビット）と、それに対する各数の8ビット（−127〜127）。復号器は、同じ整数から同じ計算で値を作る。
  - 副情報：streamと部分ごとに、t armは32 × 8 + 16 = 272ビット、pT armは256 × 8 + 16 = 2,064ビット。
  - 合わせ方の設定（100回・8,192行）は、devの1部分の手の確かめで決めた（結果としては使わない）：300回・32,768行に対して、減りの約90%を、1/4〜1/10の時間で取った。
- 符号化と復号：Tokenを付けた4つ目の成分で、FCGSの算術符号の符号化と復号が一致することを、試しで確かめた（devの小さい部分、309,030個）。

### 測るもの

- 量：シーンごとの、主な記号（fea ＋ feq ＋ geo）の理想のビットと、Tokenのビットの和B。Tokenなしのarmでは、Tokenのビットは0。
- 比べのarm cに対する、armの節約率：s_i = 100 × (B_c − B_arm) / B_c（シーンi。λとseedで平均）。

## 第1段（dev。λ4e-4）

- run：
  - FMt・seed 0の学び（80,000回）。学びの最後に、devの20シーンの全部分を、合わせたTokenで測る。
  - FMpT・FDpT・FDrpTのseed 0・1（E069のcheckpoint）を、devの20シーンの全部分で測る（6本。学びなし）。
  - Tokenなしの比べ（FM・FD・FDrのseed 0・1）は、E069の学びのrunのdevの結果（全部分、理想のビット）を使う。
- 第1段の読み方（事前に固定。第2段の形を決めるだけで、判定はしない）：
  - A：FMt vs FM（seed 0）の節約の平均が0.5%以上で、しかも2 SEより大きい。
  - B：FMt vs FMpT（seed 0）の節約の平均が0.25%以上（Tokenを使うように学ぶ上積み）。
  - P：FMpT vs FM（seed 0と1の平均）の節約の平均が0.5%以上で、しかも2 SEより大きい。
  - AとBが成り立つ → 第2段は「学ぶToken」（FMt・FDt・FDrt）。
  - そうでなく、Pが成り立つ → 第2段は「学ばずに足すToken」（FMpT・FDpT・FDrpT。E069のcheckpointをそのまま使う）。
  - どちらでもない → 第2段は回さない。「部分ごとのTokenは、devで主な記号の0.5%に届かない」と記録する。
- 記述（判定に使わない）：FDpT vs FMpT、FDpT vs FDrpT（Tokenと辞書の形の組み合わせ、λ4e-4）、streamごとの内訳、Tokenの大きさ、合わせる曲線、学ぶ曲線。

## 第2段（条件付き。第1段の読み方で形が決まる）

- arm：選ばれた形の3つ（MLP・学んだ辞書・乱数で固定した辞書）と、FM（Tokenなし）。λは1e-4・4e-4・16e-4、seedは0・1。
  - 学ぶTokenなら、FMt・FDt・FDrtを学ぶ（18本。λ4e-4・seed 0のFMtは第1段のrunを使い、新しくは17本）。
  - 学ばずに足すTokenなら、学びはない。
- 最終の評価：新しく引く「取っておく100シーン（b）」の全部分。理想のビットと、算術符号が書くビット。
  - 引き方（ここで固定）：FCGSの公式の学習リストから、E069の500シーンと、E074の取っておく100シーン（[`configs/fcgs/heldout100.json`](../../configs/fcgs/heldout100.json)）を除いた6,239シーンを、シーンのidで並べ、`numpy.random.default_rng(20261215).choice(6239, 100, replace=False)`で選び、並びの順に置く。第2段を回すときだけ取得し、それまでどの実験も読まない。
  - E069のtestの100シーンと、E074の取っておく100シーンは使わない（レビュー：同じ100シーンで続けて測ると、実質のdevになる）。
- 基準（E069の1〜4と同じ形。シーンを単位にする）：
  1. mean(s) > 2 SE(s)。
  2. どの1シーンを除いても、残りの平均 > 0。
  3. 各λで、シーンとseedの平均 > 0。
  4. mean(s) ≥ 0.5%。1〜3だけが成り立つときは、小さな効き目と記録する。
- 仮説（armの名前は、選ばれた形のもの。学ぶTokenならFMt・FDt・FDrt、学ばずに足すTokenならFMpT・FDpT・FDrpT）：
  - **H77-T（Tokenの効き目）**：Tokenを持つMLP vs FMで、1〜4がすべて成り立つ。
  - **H77-D（Tokenと組んだ辞書の形の効き目）**：Tokenを持つ辞書 vs Tokenを持つMLP と、Tokenを持つ辞書 vs Tokenを持つ乱数で固定した辞書の、両方で1〜4がすべて成り立つ。
- 復号の確かめ：第2段の評価の前に、選ばれた形の3つ（λ4e-4・seed 0）で、devの最初の3シーンの最初の部分を、合わせたTokenで符号化・復号し、一致すること（GPU 8 GB。E069の復号の確かめと同じ）。
- 記述：算術符号のビットでの同じ比べ、streamごとの内訳、Tokenのビットの割合、seedの差、E069の同じ比べ（Tokenなし）との差。
- その後（事前に固定）：
  - H77-Tが成り立ち、H77-Dが成り立たない：部分ごとのToken（固有）と共有の成分の組み合わせは効くが、辞書の形は効かない、と記録する。次は、E074の文脈（V*）とTokenを合わせた形を、別のノートで登録する。
  - H77-TとH77-Dがどちらも成り立つ：Tokenと組んだとき、辞書の形が効く。次は、項目の使われ方をTokenごとに調べることと、Tokenの単位（Regionごと。レビューのT5）を登録する。
  - H77-Tが成り立たない：devでの効き目が、新しいシーンでは再現しない、と記録する。

## 実行

- GPU：tmux `e077`、[`scripts/train/queue_E077.sh`](../../scripts/train/queue_E077.sh)（4 GB。E069の学びと同じ取り分）。
  - 試運転（判定に使わない）：本番の大きさで、FDt（いちばん重い形）を300回と、FMpTのdevの1部分の測り。
  - 第1段：FMt・seed 0の学び → 6本の測り → 集計（[`gsclab.analysis.fcgs_token`](../../src/gsclab/analysis/fcgs_token.py)）。
- 費用の見込み：FMtの学びは、E069のFM（7.6時間）と同じくらい。devの全部分の測りは、1部分30秒ほど（Tokenを合わせる時間を含む）で、1本あたり30分ほど。

## 経過

- 2026-12-14 23:03、E075が終わった（23:02）。事前に固定した読み方は「シーンごとの少しの情報で取れる余地がある」：FMの上のTの正味の減りは、fea +1.440%、feq +1.085%、geo +0.515%（どれも20/20）、主な記号で+0.844 ± 0.036%。これを受けて、このノートを事前登録する。
  - コード・設定・テスト・キューは、E075の途中（FMの14/20シーン）の間に用意した。E075の最終の数字を見た後に変えたのは、このノートの作成時刻、armの名前の誤記（FDrpt → FDrpT）と、この経過の文だけである。
  - テストは2つ通った。
    - `test_fcgs_token_extra_starts_as_e069_s_and_a_fitted_token_lowers_the_bits`：TokenExtraがE069のExtraと同じ初期値から始まり、Tokenが0ならE069のExtraとまったく同じ出力になること。FixedTokenの形、量子化、Tokenだけを合わせるとビットが減ること。
    - `test_fcgs_token_analysis_reads_phase_one`：第1段の量（主な記号＋Tokenのビット）と、A・B・Pと第2段の形の選び方。
  - 手の確かめ（結果としては使わない）：
    - Tokenの合わせ方：devの1部分（5a2052e2cf6a）で、E069のFM＋256個のToken（FMpT）。100回・8,192行で、300回・32,768行の減りの約90%（fea 1.00%と1.09%、feq 0.72%と0.77%、geo 0.26%と0.31%。合わせていない行での値）。
    - 量子化：最初の形（[−4, 4]を8ビット）は、Tokenの値が小さい（最大0.07〜0.5）ため、量子化でfeqの減りが負になった。Token自身の最大の大きさ（float16）に対する8ビットに直し、量子化の損はほぼ0になった。
    - 学び：FDt（いちばん重い形）を300回、本番の大きさで回した。GPUのピークは3.39 GiB（確保3.98 GiB）で、4 GBに収まる。1回約0.64秒（他の4つのjobとGPUを分け合って）。
    - 符号化と復号：devの小さい部分（23a1c8101358、309,030個）で、FDtのcheckpointと合わせたTokenで符号化・復号し、記号・文脈・色がすべて一致した。1M個の部分の復号の確かめは、E069と同じく8 GBが要る（4 GBでは足りなかった）。
  - GPUの順番：e073の直後に置く。E073は18:06から待っているので先に進める。E077はその後、E074の第1段のqueueが終わる（明朝）ころに始まる見込みである。
- 2026-12-15 05:02、試しが通った（04:53:14〜05:02:24。判定に使わない）。E074のe074bが04:51に終わって空いた枠に入った。
  - FDtの300回：学びの部分は985、学ぶパラメータはfea 1,684,936、feq 1,520,440、geo 1,238,816個。205秒（1回0.68秒）。GPUのピークは3.39 GiB（確保3.98 GiB）。
    - devの1部分を、合わせたTokenで測った：Tokenのビットは816（3 × 272）で、決めたとおりである。
  - FMpT（E069のFM、seed 0）で、devの最初のシーン（f49418591f84、2.4M個、3部分）を、合わせたTokenで測った：Tokenのビットはstreamごとに6,192（3部分 × 2,064）で、決めたとおりである。GPUのピークは2.87 GiB。
  - 続けて、学ばずに足すTokenの6本（FMpT・FDpT・FDrpT × seed 0・1、devの20シーン）に入った。
- 2026-12-15 05:34、FMpT・seed 0が05:33:05に終わった（[ccj3o8xj](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ccj3o8xj)、約30分）。記述である（読み方Pは、seed 0と1の平均で当てる）。
  - E069のFM・seed 0に対する節約（Tokenのビットを引いた正味、devの20シーン）：+0.759 ± 0.041%（20/20）。
  - streamごとには、fea +1.195%、feq +1.050%、geo +0.472%（どれも20/20）。
  - E075のT（FMの上の余地、+0.844%）の約9割を、送るTokenで取っている。手の確かめ（100回・8,192行で、300回・32,768行の約9割）と合う。
- 2026-12-15 07:34、学ばずに足すTokenの測りが、さらに4本終わった（記述である。読み方は、FDrpT・seed 1とFMt・seed 0がそろってから、集計のモジュールが当てる）。
  - FDpT・seed 0：[btud1olu](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/btud1olu)、06:06:28に終わった（約33分）。
  - FDrpT・seed 0：[4ivnu8r8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4ivnu8r8)、06:31:40（約25分）。
  - FMpT・seed 1：[oqcdekvw](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/oqcdekvw)、06:54:53（約23分）。
  - FDpT・seed 1：[zzlob8f5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zzlob8f5)、07:18:26（約23分）。
  - 同じ形・同じseedのTokenなし（E069のrun）に対する、Tokenのビットを引いた正味の節約（devの20シーン。どれも20/20）：

    | 比べ | seed 0 | seed 1 | fea / feq / geo（seed 0） | fea / feq / geo（seed 1） |
    |---|---|---|---|---|
    | FMpT vs FM | +0.759 ± 0.041% | +0.764 ± 0.043% | +1.195 / +1.050 / +0.472% | +1.307 / +1.132 / +0.387% |
    | FDpT vs FD | +0.735 ± 0.041% | +0.807 ± 0.049% | +1.398 / +1.058 / +0.374% | +1.312 / +1.173 / +0.443% |
    | FDrpT vs FDr | +0.750 ± 0.041% | — | +1.420 / +1.075 / +0.382% | — |

  - Tokenは、3つの形のどれにも、ほぼ同じだけ効いている（0.74〜0.81%）。
  - 辞書の形の比べ（記述）：
    - FDpT vs FMpTは、seed 0で−0.092 ± 0.007%（0/20）、seed 1で−0.122 ± 0.010%（0/20）である。Tokenなし（E069のFD vs FM）は−0.068%と−0.166%だった。Tokenを足しても、学んだ辞書はMLPより少し多いままである。
    - FDpT vs FDrpT（seed 0）は−0.041 ± 0.005%（0/20）。Tokenなしでは−0.027%だった。
  - 読み方Pの量（FMpT vs FM、seed 0と1の平均）は、+0.761 ± 0.041%（20/20）になった。PはFMtを使わないので、集計でもこの値になる。0.5%以上で、2 SEより大きい。
  - 残りは、FDrpT・seed 1（07:18:56に始まった）と、FMt・seed 0の学び（80,000回、約8時間）である。
- 2026-12-16 01:50、第2段の取っておくシーン（heldout100b）の引き方を、登録の文どおりに実装した（[`gsclab.dl3dv_gs_heldout_more`](../../src/gsclab/dl3dv_gs_heldout_more.py)。heldout100b・c・dの3つをまとめて書いた）。規則から計算したプールの大きさは6,239で、登録の文と一致した。シーンのidのファイルは、第2段を回すとき（または、後の組がこの組を除くために要るとき）に書く。シーンの取得は第2段を回すときだけで、まだ何も取得していない。テスト（`test_dl3dv_gs_heldout_later_draws_follow_their_notes`）が通った。
- 2026-12-17 02:55、FMt・seed 0の学び（80,000回）が02:43:38に終わった（[wjkpyvlg](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wjkpyvlg)、12-16 07:12:55〜、19.5時間。最後にdevの20シーンの全部分を、合わせたTokenで測った）。キューは02:44:59に第1段の集計（下の「結果」、自動生成）を書いて終わった。
  - 第1段の読み方（事前に固定）：
    - A（FMt vs FM、seed 0）：+0.712 ± 0.053%（20/20）。成り立つ。
    - B（FMt vs FMpT、seed 0）：−0.047 ± 0.039%（7/20）。0.25%に届かないので、成り立たない。
    - P（FMpT vs FM、seed 0と1の平均）：+0.761 ± 0.041%。成り立つ。
    - → 決めたとおり、第2段は「学ばずに足すToken」（FMpT・FDpT・FDrpT。E069のcheckpointをそのまま使い、学びはない）。
  - 記述（判定に使わない）：
    - Tokenを使うように80,000回学んでも（Tokenは32個）、学ばずに足すToken（256個）を超えなかった。FMt vs FMpTのstreamごとは、fea −0.054、feq −0.192、geo +0.039%。
    - Tokenのビットの割合は、FMtで0.0014%、学ばずに足すTokenで約0.010%（streamと部分ごとに272と2,064ビット）。どちらも、節約（0.7%台）に比べて小さい。
    - 学びが19.5時間かかったのは、GPUを5つのjobで分けていたためである（E069のFMの学びは7.6時間）。
  - 第2段の準備（登録の文どおり。形は上の読み方で決まった）：
    1. heldout100bを引き（`python -m gsclab.dl3dv_gs_heldout_more draw heldout100b`）、シーンを取得して確かめる。GPUは使わない。
    2. 復号の確かめ：FMpT・FDpT・FDrpT（λ4e-4・seed 0）で、devの最初の3シーンの最初の部分を、合わせたTokenで符号化・復号する（8 GB）。
    3. 評価：λ1e-4・4e-4・16e-4 × seed 0・1 × FM（Tokenなし）・FMpT・FDpT・FDrpTの24本。heldout100bの全部分の、理想のビットと算術符号が書くビット（4 GB、1本ずつ）。
       - FMpT・FDpT・FDrpT：`gsclab.fcgs_token_train`のmode=evaluate（scene_set=configs/fcgs/heldout100b.json、coded=true）。
       - FM（Tokenなし）：E069のmoduleの`trained`と`evaluate`をそのまま呼ぶ小さなmodule（`gsclab.fcgs_train_heldout`）で測る。`gsclab.fcgs_train`のmode=testは公式のtestの100シーンしか読まず、しかもE069のtestのrunが使っている最中なので、変えない。
    4. 第2段の集計（基準1〜4、H77-TとH77-D、記述）は、第2段のどのrunより前に`gsclab.analysis.fcgs_token`へ書く。
  - キューは新しいスクリプト（`queue_E077b.sh`、tmux `e077b`）にして、`configs/gpu_order.txt`のe077のすぐ後に置く。順番が前のキュー（E069のtest、E074のlane cとd、E084）がGPUを使っている間は待つ。
  - 第2段の集計のコード（`gsclab.analysis.fcgs_token`の`block2`ほか）と、Tokenなしの基準のmodule（`gsclab.fcgs_train_heldout`）を書いた。テストが2つ通った（`test_fcgs_token_analysis_applies_phase_two_s_rule`：Bの定義、λとseedの組での平均、1〜4、H77-TとH77-D、runが揃うまで判定しないこと、算術符号の行。`test_fcgs_train_heldout_lists_a_draw_s_scenes`）。
  - キューに、試し（判定に使わない。heldout100bの最初の1シーンで、FMとFMpTを算術符号まで。4 GB）を足した。新しいmoduleの道が動くことを、復号の確かめ（8 GB）の枠を待つ前に確かめるためである。
  - GPUの見込み：復号の確かめ（8 GB）は、前の4つのキュー（16 GB）が動いている間は入らない。E069のtestの最後のrunが終わる（12-18の01〜09時ころ）まで待ち、その間はe085・e078・e080を待たせる（理由は`configs/gpu_order.txt`の12-17 02:58の注）。評価の24本は1本ずつで、合わせて3〜4日の見込みである。
- 2026-12-17 03:00、キュー（tmux `e077b`）を02:59:35に始めた。heldout100bを規則どおりに引いた（プール6,239から100。[`configs/fcgs/heldout100b.json`](../../configs/fcgs/heldout100b.json)）。シーンの取得を始めた。
- 2026-12-17 03:54、heldout100bの100シーンを取得した（欠けなし）。ファイルの確かめで、sha256が100/100一致した（03:54:01）。試し（4 GB）は、E084の手のprobe（3.5 GB）が終わって空く枠（6時半ごろの見込み）を待っている。
- 2026-12-17 05:30、第2段のGPUの取り分を直した（どの第2段のjobも回る前。判定・測るもの・順番は変えない）：試しを4 GBから3.5 GBに、復号の確かめを8 GBから7.5 GBにした（[`queue_E077b.sh`](../../scripts/train/queue_E077b.sh)の注）。
  - 理由：E084の手のprobeが05:27に終わっても、試しの4 GBが入らなかった。E074のe074cとe074dは、いまの4 GBのjobの後の5 GBのjobのために、それぞれ1 GBを押さえている。e069t・e074c・e074d・e084の16 GBと合わせると、空きは3.5 GBである。E069のtestが終わった後も7.5 GBで、8 GBは、E074とE084のキューが続く間（1週間ほど）入らず、その間e077bが後ろのキューをすべて待たせる。02:58のGPUの見込み（下の`configs/gpu_order.txt`の注）は、この押さえを数えていなかった。
  - 7.5 GBで足りる見込み：E069の復号の確かめは、901,351個の部分で最大5.26 GiB、100万個の部分で5.5 GBを少し超えた。100万個への比例では5.84 GiBで、7.5 GiBは1.7 GiBの余裕がある。足りなければ、そのjobが2回止まってキューが止まる（判定はしない）。
  - 試しは、devの測りで最大2.87 GiB（FMpT、算術符号なし）、E069のtestのrunで2.96 GiB（算術符号あり）だった。3.5 GBで回す。
  - キューは、待っている間（GPUは持っていない）に止めて、直したスクリプトで始め直した。取得とファイルの確かめは、済んだシーンを飛ばしてやり直す。
- 2026-12-17 05:55、試し（判定に使わない）は05:37〜05:54に回り、FMとFMpTの両方が、heldout100bの最初のシーン（0073a85d29b8、4部分）の結果を書いた（GPUのピークは2.90・2.91 GiB、確保は3.40・3.51 GiB）。ところが、試しの確かめでキューが止まった。
  - 原因は、私の書いた確かめの誤りである。「算術符号のビットが理想のビットの±2%以内」としたが、feaはFCGSの符号器の余分で理想より8%前後多いのが普通である（E069のtestのFMで8.4%。この日の朝、自分で測った値）。試しでは、FMのfeaが1.0784倍、FMpTのfeaが1.0799倍で、feqとgeoは1.0012〜1.0026倍だった。
  - 確かめの範囲を0.995〜1.15倍に直して、キューを始め直した（試しの結果は済んでいるので回し直さず、確かめだけを当て直す）。
  - 記述（判定に使わない）：このシーンで、FMpT vs FM（理想のビット＋Token）は約+0.96%。Tokenのビットはstreamごとに8,256（4部分 × 2,064）で、決めたとおりである。
- 2026-12-17 06:11、第2段の評価の取り分を4 GBから3.5 GBにした（どの評価も回る前。判定・測るもの・順番は変えない）。
  - 理由：E069のtestが終わった後の空きは7.5 GB（05:30の項）。評価が4 GBなら、残りの3.5 GBに、後ろのE085の学び（4 GB）が入らず、記憶の線が3〜4日止まる。3.5 GBなら両方が回る。
  - 3.5 GBで足りる見込み：試しのピークは、heldout100bの最初のシーン（1M個の部分が4つ、算術符号まで）でFM 2.90 GiB・FMpT 2.91 GiB（確保3.40・3.51 GiB）。E069のtestのrunは2.96 GiBだった。足りない評価は、2回止まった後に飛ばし、後で4 GBで回し直す。
  - キューは、試しの枠を待っている間（GPUは持っていない）に止めて、始め直した。
- 2026-12-17 11:01、試しの確かめが11:00:29に通った（判定に使わない）。試しの枠（3.5 GB）が、E084の手のprobe 2の終わり（10:58）で空いた。試しの結果は05:54のものをそのまま使い、確かめだけを当てた：算術符号のビットと理想のビットの比は、FMでfea 1.0784・feq 1.0023・geo 1.0012、FMpTでfea 1.0799・feq 1.0026・geo 1.0015（範囲0.995〜1.15の中）。Tokenのビットは、FMpTで部分ごとに決めたとおり（streamごとに8,256）。
  - 次：復号の確かめ（7.5 GB）。E069のtestの最後のrunが終わって空く枠を待つ。
- 2026-12-19 00:43、第2段の復号の確かめ3本（λ4e-4・seed 0。devの最初の3シーンの最初の部分）が、どれも一致した（記号・文脈・色がすべて同じ。all_equal）。判定には使わない。
  - FMpT：[ezn2bmow](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ezn2bmow)、12-18 23:41:11〜00:01:36（19分）。
  - FDpT：[rslpf8qg](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rslpf8qg)、〜00:22:24（19分）。
  - FDrpT：[sfl2jsle](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sfl2jsle)、〜00:41:21（17分）。
  - W&Bの記録は3本とも揃っている（`finished`、all_equal＝1）。
  - 12-18 13:23ごろの再起動のとき、キューはGPUを持たずに枠を待っていた（失ったものはない）。13:30:25に始め直し、heldout100bの確かめを13:37:06にやり直した。E069のtestの最後のrunが終わって空いた枠（7.5 GB）で、23:41:11に復号の確かめを始めた。
  - 評価の24本（heldout100b、3.5 GB）は、00:41:54に、λ4e-4のFM・seed 0から始まった。
- 2026-12-19 18:07、第2段の評価（heldout100bの全部分）の最初の2本が終わっていた。判定は24本が揃ってから行うので、ここは記述である。
  - FM（λ4e-4・seed 0）：[so57ecoc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/so57ecoc)、00:41:54〜07:08:49（6.4時間）。
  - FMpT（λ4e-4・seed 0）：[ucbdxadd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ucbdxadd)、07:08:49〜15:36:46（8.5時間）。
  - W&Bの記録は2本とも`finished`。どちらも100シーンが揃っている。
  - FMpT vs FM（主な記号の理想のビット＋Tokenのビット）：シーンごとの平均+0.813 ± 0.020%（100/100）、全体で+0.816%。算術符号のビットでは+0.792 ± 0.020%（100/100）。第1段（devの20シーン、seed 0）は+0.759 ± 0.041%（20/20）だった。
  - streamごと（理想のビット、シーンの平均）：fea +1.234%、feq +1.192%、geo +0.481%。第1段（seed 0）はfea +1.195%、feq +1.050%、geo +0.472%だった。
  - Tokenのビットの割合（FMpT、シーンの平均）：0.0109%。
  - 算術符号のビット／理想のビット：FMはfea 1.0838・feq 1.0031・geo 1.0014、FMpTはfea 1.0850・feq 1.0032・geo 1.0015。
  - 3本目（FDpT、λ4e-4・seed 0）を15:39:15に始めた（[laf9clsi](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/laf9clsi)）。
  - 1本に6〜8.5時間かかっている（GPUを5つのjobで分けているため）。このままだと、残りの22本に7日ほどかかる。
  - キューは、評価が終わったときに「done」の行を書かず、次の評価を始める。そのため、この2本の終わりに気づくのが遅れた。今後は台帳（`runs.jsonl`）に増えた行でも気づくようにした。
- 2026-12-19 23:25、第2段の評価の3本目（FDpT、λ4e-4・seed 0）が23:21:12に終わった（[laf9clsi](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/laf9clsi)、15:39:15〜、7.7時間。W&Bでも`finished`。100シーンが揃っている）。判定は24本が揃ってから行うので、ここは記述である。
  - FDpT vs FMpT（主な記号の理想のビット＋Tokenのビット）：シーンごとの平均−0.094 ± 0.004%（FDpTのほうが少ないのは1/100）、全体で−0.088%。算術符号のビットでは−0.095 ± 0.004%（1/100）。E069のtest（Tokenなし）のFD vs FMは−0.090 ± 0.004%だった。Tokenを足しても、学んだ辞書は同じ大きさのMLPよりわずかに多い。
  - streamごと（FDpT vs FMpT、理想のビット＋Token、シーンの平均）：fea +0.714%、feq −0.158%、geo −0.253%。辞書はfeaでは少なく、feqとgeoで多い。
  - FDpT vs FM：+0.719 ± 0.020%（100/100）、全体で+0.729%。算術符号のビットでは+0.698 ± 0.020%（100/100）。
  - Tokenのビットの割合（FDpT、シーンの平均）：0.0109%。算術符号のビット／理想のビット：fea 1.0856・feq 1.0032・geo 1.0016。
  - 4本目（FDrpT、λ4e-4・seed 0）を23:22:26に始めた（[zp5r86r2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zp5r86r2)）。H77-Dの比べのもう一方（FDpT vs FDrpT）は、これが終わってから並べる。
- 2026-12-20 07:23、第2段の評価の4本目（FDrpT、λ4e-4・seed 0）が07:19:21に終わった（[zp5r86r2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zp5r86r2)、23:22:26〜、7.9時間。100シーンが揃っている）。判定は24本が揃ってから行う。
  - FDpT vs FDrpT（H77-Dの比べのもう一方：Tokenを持つ学んだ辞書と、Tokenを持つ乱数で固定した辞書）：
    - シーンごとの平均−0.034 ± 0.003%（FDpTのほうが少ないのは9/100）、全体で−0.029%。
    - 算術符号のビットでは−0.033 ± 0.003%（8/100）。
    - streamごと：fea −0.018%、feq −0.015%、geo −0.048%。
    - devでは、seed 0が−0.041 ± 0.005%（0/20）、seed 1が+0.074 ± 0.007%（20/20）だった。
  - FDrpT vs FMpT：−0.060 ± 0.004%（7/100）。FDrpT vs FM：+0.753 ± 0.020%（100/100）、算術符号のビットでは+0.731%。
  - Tokenのビットの割合（FDrpT、シーンの平均）は0.0109%。算術符号のビット／理想のビットは、fea 1.0856・feq 1.0032・geo 1.0016で、FDpTと同じだった。
  - 読み（記述）：λ4e-4・seed 0では、Tokenを持つ学んだ辞書は、同じ大きさのMLP（−0.094%）にも、乱数で固定した辞書（−0.034%）にも、わずかに及ばない。E069のtest（Tokenなし）と同じ向きである。
  - 5本目（FM、λ4e-4・seed 1）を07:21:18に始めた（[aua1bvoj](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/aua1bvoj)）。
- 2026-12-20 12:16、第2段の評価の5本目（FM、λ4e-4・seed 1）が12:14に終わった（[aua1bvoj](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/aua1bvoj)、07:21:18〜、4.9時間。100シーンが揃っている）。判定は24本が揃ってから行うので、ここは記述である。
  - seedの差（FMのseed 1 vs seed 0、主な記号の理想のビット）：
    - シーンごとの平均+0.119 ± 0.018%（seed 1のほうが少ないのは77/100、−0.239〜+0.792%）、全体で+0.079%。
    - 算術符号のビットでは+0.117 ± 0.017%（76/100）。
    - streamごと（シーンの平均）：fea +0.955%（98/100）、feq +0.087%（56/100）、geo −0.059%（31/100）。
  - 算術符号のビット／理想のビット（seed 1）：fea 1.0844・feq 1.0030・geo 1.0014。seed 0は1.0838・1.0031・1.0014だった。
  - 仮説の比べは、どれも同じseedのarmどうしの対である。この元のモデルのseedの差（約0.1%）は、比べに直接は入らない。ただし、同じ大きさの差がarmの比べのseedごとの揺れにも出うる。devのFDpT vs FDrpTは、seed 0が−0.041%、seed 1が+0.074%だった。
  - 6本目（FMpT、λ4e-4・seed 1）を12:14:25に始めた（[fqki5gr2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fqki5gr2)）。
- 2026-12-20 18:31、第2段の評価の6本目（FMpT、λ4e-4・seed 1）が18:29に終わった（[fqki5gr2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fqki5gr2)、12:14:25〜、6.3時間。100シーンが揃っている）。判定は24本が揃ってから行うので、ここは記述である。
  - FMpT vs FM（H77-Tの比べ。λ4e-4・seed 1。主な記号の理想のビット＋Tokenのビット）：
    - シーンごとの平均+0.760 ± 0.019%（100/100、最小+0.369%）、全体で+0.793%。
    - 算術符号のビットでは+0.739 ± 0.018%（100/100）、全体で+0.771%。
    - streamごと（シーンの平均）：fea +1.316%、feq +1.140%、geo +0.392%。
    - seed 0は+0.813 ± 0.020%（100/100）だった。λ4e-4の2つのseedの平均は、シーンごとに+0.786 ± 0.018%（100/100）である。判定は、3つのλの6つの対で行う。
  - Tokenのビットの割合（FMpT・seed 1、シーンの平均）：0.0109%。算術符号のビット／理想のビット：fea 1.0858・feq 1.0032・geo 1.0016。
  - 7本目（FDpT、λ4e-4・seed 1）を18:30:00に始めた（[470de8af](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/470de8af)）。
- 2026-12-21 01:41、第2段の評価の7本目（FDpT、λ4e-4・seed 1）が01:39に終わった（[470de8af](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/470de8af)、12-20 18:30:00〜、7.2時間。100シーンが揃っている）。判定は24本が揃ってから行うので、ここは記述である。
  - FDpT vs FMpT（H77-Dの比べの一方。λ4e-4・seed 1。主な記号の理想のビット＋Tokenのビット）：
    - シーンごとの平均−0.127 ± 0.005%（FDpTのほうが少ないのは1/100）、全体で−0.109%。
    - 算術符号のビットでは−0.119 ± 0.005%（1/100）。
    - streamごと（シーンの平均）：fea −0.407%、feq −0.248%、geo +0.011%。seed 0は、fea +0.714%、feq −0.158%、geo −0.253%だった。辞書が少ないstreamは、seedで入れ替わる。合計では、どちらのseedでもMLPよりわずかに多い。
    - seed 0は−0.094 ± 0.004%（1/100）だった。λ4e-4の2つのseedの平均は、シーンごとに−0.110 ± 0.003%（0/100）である。
  - FDpT vs FM：+0.634 ± 0.020%（100/100）、全体で+0.685%。算術符号のビットでは+0.621%。
  - Tokenのビットの割合（FDpT・seed 1、シーンの平均）：0.0109%。算術符号のビット／理想のビット：fea 1.0852・feq 1.0031・geo 1.0015。
  - 8本目（FDrpT、λ4e-4・seed 1）を01:40:33に始めた（[5gpljdzk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5gpljdzk)）。これでλ4e-4の8本が揃う。
- 2026-12-21 08:01、第2段の評価の8本目（FDrpT、λ4e-4・seed 1）が07:58に終わった（[5gpljdzk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5gpljdzk)、01:40:33〜、6.3時間。100シーンが揃っている）。これで、λ4e-4の8本（4つのarm × 2つのseed）が揃った。判定は24本が揃ってから行うので、ここは記述である。
  - 数字（heldout100bの100シーン、主な記号の理想のビット＋Tokenのビット）。シーンごとの平均 ± SEで、括弧の中は正のシーンの数である。
    | 比べ | seed 0 | seed 1 | 2つのseedの平均 | 算術符号のビット（2つのseedの平均） |
    |---|---|---|---|---|
    | FMpT vs FM（H77-T） | +0.813 ± 0.020%（100/100） | +0.760 ± 0.019%（100/100） | +0.786 ± 0.018%（100/100） | +0.766 ± 0.018%（100/100） |
    | FDpT vs FMpT（H77-D） | −0.094 ± 0.004%（1/100） | −0.127 ± 0.005%（1/100） | −0.110 ± 0.003%（0/100） | −0.107 ± 0.003%（0/100） |
    | FDpT vs FDrpT（H77-D） | −0.034 ± 0.003%（9/100） | +0.057 ± 0.004%（94/100） | +0.012 ± 0.002%（67/100） | +0.012 ± 0.002%（67/100） |
    | FDrpT vs FMpT | −0.060 ± 0.004%（7/100） | −0.184 ± 0.005%（0/100） | −0.122 ± 0.003%（0/100） | −0.119 ± 0.002%（0/100） |
    | FDrpT vs FM | +0.753 ± 0.020%（100/100） | +0.577 ± 0.020%（100/100） | +0.665 ± 0.018%（100/100） | +0.648 ± 0.018%（100/100） |
  - FDpT vs FDrpTのstreamごと（シーンの平均）：
    - seed 1は、fea +0.664%、feq −0.029%、geo −0.039%だった。
    - seed 0は、fea −0.018%、feq −0.015%、geo −0.048%だった。
    - 学んだ辞書が乱数で固定した辞書より少ないのは、seed 1のfeaだけである。
  - FDrpTのseed 1 vs seed 0：−0.058 ± 0.007%（seed 1が少ないのは20/100）。ほかのarmは、FMが+0.119%、FMpTが+0.066%、FDpTが+0.033%だった。
  - Tokenのビットの割合（FDrpT・seed 1）：0.0109%。算術符号のビット／理想のビット：fea 1.0847・feq 1.0031・geo 1.0015。
  - 基準との関係（判定の記録は、登録どおり24本が揃ってから、`gsclab.analysis.fcgs_token`の集計で書く）：
    - 基準3は「各λで、シーンとseedの平均 > 0」である。FDpT vs FMpTのλ4e-4の平均は−0.110%なので、残りの16本がどうであっても、この比べで1〜4がすべて成り立つことはない。H77-D（両方の比べで1〜4）は、ここで成り立たないことが決まった。
    - H77-T（FMpT vs FM）は、λ4e-4では、2つのseedとも100/100で、平均+0.786%である。基準3と4が成り立つかは、λ1e-4と16e-4のFMとFMpT（8本）で決まる。
    - 学んだ辞書（FDpT）は、λ4e-4で、同じ大きさのMLP（FMpT）より0.110%多い。乱数で固定した辞書（FDrpT）との差は+0.012%で、向きはseedで変わる。12-21のresearch logの読み（学んで送る共有の表は、seedの揺れの範囲でしか違わない）と合う。
  - 上の数字のスクリプトと出力：[`e077_lambda_describe.py`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe.py)、[`e077_lambda_describe_lmb0.0004.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0004.txt)（`python -I e077_lambda_describe.py 0.0004`。CPUだけで、runの`results.json`を読む）。
  - キュー：07:59:18に、λ1e-4の1本目（FM・seed 0、[wi5d5fsb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wi5d5fsb)）が3.5 GBで始まった。残りは16本である。
  - 見込み：1本4.9〜7.2時間なので、約4日、12-25ごろに24本が揃う。
- 2026-12-21 10:13（UTC）λ1e-4のFM・seed 0が、符号化の途中で3.5 GBを超えて止まった。値を変えずに符号化のメモリを減らし、続きを回す。
  - 何が起きたか：
    - 1回目（[wi5d5fsb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wi5d5fsb)）は07:59:18に始まり、09:43:53に止まった（開始から1.7時間、heldout100bの評価の途中）。
    - 止まった所は、FCGSの算術符号化（`encoder_gaussian_mixed`）が確率表を作る`calculate_cdf`である。364 MiBを確保しようとした時点で、PyTorchの確保は3.26 GiB、上限は3.51 GiBだった。
    - 登録の手順（12-17 06:11）は「足りない評価は、2回止まった後に飛ばし、後で4 GBで回し直す」である。2回目（[ke3co0l0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ke3co0l0)）は09:45:12に始まった。同じコードで同じ記号を符号化するので、同じ所で止まるはずだった。
  - 原因：
    - 確率表は「記号の数×値の幅」の大きさである。FCGSの関数は、1つのファイル（`coded_rows`では100,000記号）の表を丸ごと作る。混合の成分ごとに表を作って足すので、最大で4枚を同時に持つ（足し合わせ中の表、前の成分の重みを掛けた表、次の成分の`calculate_cdf`の出力、その重みを掛けた表）。
    - λ1e-4では値の幅が広い。止まったファイルは954段にわたり、表1枚が364 MiBになった（364 MiB ÷ (100,000記号 × 4バイト) = 954段）。4枚で1.42 GiBになる。
    - λ4e-4の8本は、この上限で通っていた。λ1e-4の残りの7本も同じ記号を符号化する（armが違っても記号は同じ）ので、同じ所で止まる見込みだった。
    - 12-17の試し（3.5 GBの根拠）は、λ4e-4だけで回していた。λごとに試していなかったのが見落としである。
  - 直したこと（値は変えない。commit 43e4a24）：
    - `gsclab.fcgs_dict.coded_rows`の符号化を、FCGSの関数と同じファイルを書く`encode_mixed`に替えた。
    - FCGSの符号器（CUDAの`arithmetic_encode`）は、10,000記号の区切りごとに、その記号の行の表だけを使って独立に符号化し、出力を順につなぐ（`third_party/FCGS/submodules/arithmetic/arithmetic_kernel.cu`を読んで確かめた）。
    - そこで、区切りをまとめた群（表が64 MiB以下、少なくとも1区切り）ごとに表を作って符号化し、出力を順につなぐ。群の表は、32 MiB以下の行のまとまりごとに埋める。
    - 各行の表はその行の入力だけで決まる（`calculate_cdf`のkernel）。成分の和とclampは、FCGSと同じ順に要素ごとに計算する。だから値は1つも変わらない。
    - 表のメモリは、値の幅によらず約160 MiB以下になる（1区切りの表が64 MiBを超える、1,677段より広いファイルでは、その1区切りの表の分）。
  - 確かめ（GPU、1 GBの手動の確かめ、10:02〜10:09）：
    - 乱数の混合で、FCGSの`encoder_gaussian_mixed_chunk`と比べた。成分は1〜4、刻みは1またはばらばら、値の幅は2〜約2,200段、記号は1〜230,001個である。
    - 表の大きさの上限を3通り（既定の64 MiB、4 MiB、4 KiBまたは256 KiB）にして、群が1つ・多数、群が1区切り・複数区切り、まとまりが1つ・多数の場合を通した。
    - 204通りすべてで、書いたファイルがバイト単位で一致し、ビット数も一致した。
    - 幅の広いファイル（25,000記号・905段・成分4）のピーク：FCGSは345 MiB（表4.00枚分）、こちらは131 MiB（1.51枚分）。
    - スクリプトと出力：[`encode_mixed_test.py`](../../scripts/analysis/hand_probes/E077/encode_mixed_test.py)、[`encode_mixed_test.txt`](../../scripts/analysis/hand_probes/E077/encode_mixed_test.txt)。
  - 運用：
    - 2回目は古いコードのまま動いていたので、10:10:18に止めた（評価のプロセスにSIGTERM）。キューは10:11:17に「2回失敗、飛ばす」と記録し、10:12:10にFMpT（λ1e-4・seed 0、[mt9g1nl4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mt9g1nl4)、commit 43e4a24）を新しいコードで始めた。
    - 飛ばしたFM・seed 0は、1本だけのキュー[`queue_E077c.sh`](../../scripts/train/queue_E077c.sh)で回す。順番表（`configs/gpu_order.txt`）では、e077bのすぐ後、e086より前に置いた。枠（3.5 GB）が空き次第回り、5〜6.5時間かかる見込みである。
    - 登録は「後で4 GBで回し直す」だった。値は同じで、ピークが記号の幅で増えなくなったので、3.5 GBで回す。
    - そのキューがe077bより後に終わったときは、そのキューが`gsclab.analysis.fcgs_token`で結果の節を書く。先に終わったときは、e077bが最後に書く。
    - 判定の基準、arm、シーン、λ、seedは変えていない。
- 2026-12-21 16:16、第2段の評価の9本目（FMpT、λ1e-4・seed 0）が16:11に終わった（[mt9g1nl4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mt9g1nl4)、10:12:10〜、6.0時間。100シーンが揃っている。W&Bでも`finished`）。
  - `encode_mixed`（43e4a24）で符号化した最初の評価である。λ1e-4の100シーンを、3.5 GBの上限の中で最後まで符号化した。armが違っても符号化する記号は同じなので、FMが止まった954段のファイルも、ここで符号化されている。
  - 記述（判定には使わない。同じλのFMはまだ無い）：主な記号の実際のビット＋Tokenのビットは、118.163ビット/個（λ4e-4のFMpT・seed 0は87.905）。理想のビットに対する比は、全体で1.0100、streamごとにfeaが1.0779、feqが1.0036、geoが1.0018である。
  - e077bは、次の評価（FDpT、λ1e-4・seed 0、[m149sig9](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m149sig9)）を16:14:53に始めた。24本のうち9本が終わった。残りは、このFDpTのほかに、e077bの13本と、e077cのFM（λ1e-4・seed 0、枠の空きを待っている）である。
- 2026-12-21 22:41、第2段の評価の10本目（FDpT、λ1e-4・seed 0）が22:38に終わった（[m149sig9](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m149sig9)、16:14:53〜、6.4時間。100シーンが揃っている）。
  - 記述（判定は24本が揃ってから）。FDpT vs FMpT（λ1e-4・seed 0、正はFDpTのほうが少ない）：理想のビットで−0.097 ± 0.005%（FDpTのほうが少ないのは2/100、合計−0.090%）、実際のビットで−0.099 ± 0.005%（2/100、合計−0.091%）。
    - streamごと（理想）：feaは+1.751%、feqは−0.192%、geoは−0.358%。学んだ辞書の表はfeaで減らし、feqとgeoで増やす。λ4e-4（2つのseedの平均−0.110 ± 0.003%）と同じ向きである。
    - H77-Dが成り立たないことは、λ4e-4の基準3ですでに決まっている（12-21 08:01）。
  - 実際のビット／理想のビットの比（FDpT）：feaは1.0793、feqは1.0036、geoは1.0019で、FMpT（1.0779、1.0036、1.0018）とほぼ同じである。
  - e077bは、次の評価（FDrpT、λ1e-4・seed 0、[r9dvxgqc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r9dvxgqc)）を22:39:54に始めた。24本のうち10本が終わった。
  - スクリプトと出力：[`e077_lambda_describe.py`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe.py)、[`e077_lambda_describe_lmb0.0001_FDpT_seed0.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FDpT_seed0.txt)（`python -I e077_lambda_describe.py 0.0001`）。
- 2026-12-22 06:22、第2段の評価の11本目（FDrpT、λ1e-4・seed 0）が06:20に終わった（[r9dvxgqc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r9dvxgqc)、22:39:54〜、7.7時間。100シーンが揃っている。W&Bはfinished）。
  - 記述（判定は24本が揃ってから。正は左のarmのほうが少ない。主な記号のビット＋Tokenのビット）：
    | 比べ（λ1e-4・seed 0） | 理想のビット | 実際のビット | fea | feq | geo |
    |---|---|---|---|---|---|
    | FDpT vs FDrpT（H77-Dの比べのもう一方） | +0.050 ± 0.004%（86/100、合計+0.059%） | +0.047 ± 0.004%（85/100、合計+0.057%） | +1.539% | −0.033% | −0.154% |
    | FDrpT vs FMpT | −0.147 ± 0.004%（0/100、合計−0.149%） | −0.146 ± 0.004%（0/100、合計−0.148%） | +0.215% | −0.159% | −0.204% |
    - λ4e-4では、FDpT vs FDrpTがseed 0で−0.034%、seed 1で+0.057%（2つのseedの平均+0.012 ± 0.002%）、FDrpT vs FMpTが2つのseedの平均で−0.122 ± 0.003%（0/100）だった。
    - λ1e-4・seed 0でも、同じ大きさのMLP（FMpT）が、学んだ表（FDpT）と乱数で固定した表（FDrpT）のどちらより少ない。学んだ表と乱数の表の差は、0.05%である。
    - streamごとには、学んだ表はfeaで乱数の表より1.5%少なく、feqとgeoでわずかに多い。λ1e-4・seed 0のFDpT vs FMpTと同じ形である。
  - 実際のビット／理想のビットの比（FDrpT）：feaは1.0781、feqは1.0036、geoは1.0019で、FMpTとFDpTとほぼ同じである。
  - 24本のうち11本が終わった。e077bの次の評価（FM、λ1e-4・seed 1、3.5 GB）は、E085の全体の復号の確かめ（8 GB。GPUの順番でe077bより前）が先に空きを取るので、待っている。e077cのFM（λ1e-4・seed 0）も、空きを待っている。
  - スクリプトと出力：[`e077_lambda_describe.py`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe.py)、[`e077_lambda_describe_lmb0.0001_FDrpT_seed0.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FDrpT_seed0.txt)（`python -I e077_lambda_describe.py 0.0001`）。
- 2026-12-22 11:15、第2段の評価の12本目（FM、λ1e-4・seed 1）が11:13に終わった（[kd7ziba5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kd7ziba5)、06:44:15〜、4.5時間。100シーンが揃っている。W&Bはfinished）。
  - `encode_mixed`で符号化したλ1e-4のFMの、最初の評価である。3.5 GBの上限の中で最後まで符号化した（seed 0のFMは、FCGSの関数のときに12-21に2回止まった。e077cで回し直す）。
  - 記述（同じseedのTokenのarmはまだ無いので、比べはない）：主な記号の実際のビットは119.055ビット/個、理想のビットは117.903ビット/個である。実際のビット／理想のビットの比は、feaが1.0778、feqが1.0034、geoが1.0016で、seed 0のTokenのarm（FMpT・FDpT・FDrpT）とほぼ同じである。
  - 24本のうち12本が終わった。e077bの次は、FMpT（λ1e-4・seed 1）である。e077cのFM（λ1e-4・seed 0）は、まだ空きを待っている。
  - スクリプトと出力：[`e077_lambda_describe_lmb0.0001_FM_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FM_seed1.txt)（`python -I e077_lambda_describe.py 0.0001`）。
- 2026-12-22 18:18、第2段の評価の13本目（FMpT、λ1e-4・seed 1）が18:15に終わった（[h539xh0y](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h539xh0y)、11:16:30〜、7.0時間。100シーンが揃っている。W&Bはfinished）。
  - 記述（判定は24本が揃ってから）。FMpT vs FM（H77-Tの比べ。λ1e-4・seed 1。正はFMpTのほうが少ない）：
    - 理想のビットで+0.768 ± 0.022%（100/100、合計+0.798%）、実際のビットで+0.748 ± 0.022%（100/100、合計+0.775%）。
    - streamごと（理想）：feaが+1.279%、feqが+1.084%、geoが+0.352%。
    - λ4e-4では、seed 1が+0.760 ± 0.019%（理想）、2つのseedの平均が+0.786 ± 0.018%（実際のビットで+0.766%）だった。λ1e-4でも、Tokenの効き目はほぼ同じ大きさである。
  - FMpTのseed 1 vs seed 0（λ1e-4、同じ行の理想のビット。正はseed 1のほうが少ない）：+0.029 ± 0.006%（66/100、合計+0.025%）。
  - 実際のビット／理想のビットの比（FMpT・seed 1）：feaが1.0790、feqが1.0036、geoが1.0018。
  - 24本のうち13本が終わった。e077bの次は、FDpT（λ1e-4・seed 1）である。e077cのFM（λ1e-4・seed 0）は、まだ空きを待っている。
  - 出力：[`e077_lambda_describe_lmb0.0001_FMpT_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FMpT_seed1.txt)（`python -I e077_lambda_describe.py 0.0001`）。
- 2026-12-23 01:46、第2段の評価の14本目（FDpT、λ1e-4・seed 1）が01:43に終わった（[7paz11t8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7paz11t8)、12-22 18:19:31〜、7.4時間。100シーンが揃っている。W&Bはfinished）。
  - 記述（判定は24本が揃ってから）。正は左のarmのほうが少ない。主な記号のビット＋Tokenのビット：
    | 比べ（λ1e-4） | seed 1：理想のビット | seed 1：実際のビット | seed 1：fea / feq / geo（理想） | 2つのseedの平均：理想 / 実際 |
    |---|---|---|---|---|
    | FDpT vs FMpT（H77-Dの比べの一方） | −0.118 ± 0.004%（0/100、合計−0.111%） | −0.115 ± 0.004%（0/100、合計−0.108%） | −0.467% / −0.217% / +0.048% | −0.108 ± 0.003%（0/100） / −0.107 ± 0.003%（0/100） |
    | FDpT vs FM | +0.651 ± 0.022%（100/100、合計+0.688%） | +0.634 ± 0.022%（100/100、合計+0.669%） | +0.818% / +0.869% / +0.400% | （seed 0のFMは、e077cで回し直す） |
    - λ4e-4では、FDpT vs FMpTの2つのseedの平均が−0.110 ± 0.003%（実際のビットで−0.107%）だった。λ1e-4でもほぼ同じ大きさで、学んだ表は同じ大きさのMLPより約0.11%多い。
    - streamごとのFDpT vs FMpTは、seedで形が違う。feaはseed 0で+1.751%、seed 1で−0.467%だった。feqとgeoは、どちらのseedでもFDpTのほうが多いか、ほぼ同じである（feqは−0.192%と−0.217%、geoは−0.358%と+0.048%）。
    - 第1段（devの20シーン、λ4e-4。結果の節の「第1段の集計」）でも、feaはseed 0で+0.823%、seed 1で−0.423%と、同じ向きに分かれていた。
  - FDpTのseed 1 vs seed 0（λ1e-4、同じ行の理想のビット。正はseed 1のほうが少ない）：+0.007 ± 0.006%（55/100、合計+0.004%）。主な記号の合計では、seedの差は小さい。
  - Tokenのビットの割合（FDpT・seed 1）：0.0081%。実際のビット／理想のビットの比：feaが1.0786、feqが1.0035、geoが1.0018。
  - 24本のうち14本が終わった。e077bの次は、FDrpT（λ1e-4・seed 1）で、いま空きの確かめをしている。e077cのFM（λ1e-4・seed 0）は、まだ空きを待っている。
  - 出力：[`e077_lambda_describe_lmb0.0001_FDpT_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FDpT_seed1.txt)（`python -I e077_lambda_describe.py 0.0001`）。
- 2026-12-23 11:57、第2段の評価の15本目（FDrpT、λ1e-4・seed 1）が11:54に終わった（[wbutbewz](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wbutbewz)、01:47:11〜、10.1時間。100シーンが揃っている。W&Bはfinished）。
  - 記述（判定は24本が揃ってから）。正は左のarmのほうが少ない。主な記号のビット＋Tokenのビット：
    | 比べ（λ1e-4） | seed 1：理想のビット | seed 1：実際のビット | seed 1：fea / feq / geo（理想） | 2つのseedの平均：理想 / 実際 |
    |---|---|---|---|---|
    | FDpT vs FDrpT（H77-Dの比べのもう一方） | +0.034 ± 0.003%（86/100、合計+0.029%） | +0.034 ± 0.003%（87/100、合計+0.029%） | +0.018% / +0.036% / +0.036% | +0.042 ± 0.003%（94/100） / +0.041 ± 0.003%（94/100） |
    | FDrpT vs FMpT | −0.152 ± 0.005%（0/100、合計−0.139%） | −0.149 ± 0.005%（0/100、合計−0.137%） | −0.485% / −0.253% / +0.011% | −0.149 ± 0.003%（0/100） / −0.148 ± 0.003%（0/100） |
    | FDrpT vs FM | +0.617 ± 0.022%（100/100、合計+0.660%） | +0.600 ± 0.022%（100/100、合計+0.640%） | +0.800% / +0.834% / +0.364% | （seed 0のFMは、e077cで回し直す） |
    - λ4e-4では、2つのseedの平均が、FDpT vs FDrpTで+0.012 ± 0.002%（67/100）、FDrpT vs FMpTで−0.122 ± 0.003%（0/100）だった。
    - λ1e-4では、学んだ表（FDpT）が乱数で固定した表（FDrpT）より、2つのseedとも少し少ない（seed 0で+0.050%、seed 1で+0.034%）。同じ大きさのMLP（FMpT）に対しては、どちらの表も多い（2つのseedの平均で、FDpTが−0.108%、FDrpTが−0.149%）。
    - feaは、seedで形が違う。seed 0では、学んだ表が他の2つより少なかった（FDrpTより1.539%、FMpTより1.751%）。seed 1では、学んだ表と乱数の表がほぼ同じで（+0.018%）、どちらもFMpTより多い（−0.467%と−0.485%）。
  - FDrpTのseed 1 vs seed 0（λ1e-4、同じ行の理想のビット。正はseed 1のほうが少ない）：+0.023 ± 0.006%（72/100、合計+0.035%）。
  - Tokenのビットの割合（FDrpT・seed 1）：0.0081%。実際のビット／理想のビットの比：feaが1.0786、feqが1.0035、geoが1.0018。
  - 評価は10.1時間で、同じλ・seedのFDpT（7.4時間）より長かった。
  - 24本のうち15本が終わった。λ1e-4は、e077cのFM（seed 0）だけが残っている。e077bの次は、λ16e-4・seed 0のFM（3.5 GB）で、いま空きの確かめをしている。
  - 出力：[`e077_lambda_describe_lmb0.0001_FDrpT_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FDrpT_seed1.txt)（`python -I e077_lambda_describe.py 0.0001`）。
- 2026-12-23 18:42、第2段の評価の16本目（FM、λ16e-4・seed 0）が18:38に終わった（[sbv4jw1a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sbv4jw1a)、12:00:22〜、6.7時間。100シーンが揃っている。W&Bはfinished）。λ16e-4の最初の評価で、`encode_mixed`で3.5 GBの上限の中で最後まで符号化した。
  - 記述（同じλのTokenのarmはまだ無いので、比べはない）：主な記号の実際のビットは63.470ビット/個、理想のビットは62.152ビット/個である。
  - 実際のビット／理想のビットの比は1.0212（feaが1.0944、feqが1.0031、geoが1.0013）だった。FMのλ4e-4（2つのseedとも1.0137）とλ1e-4（seed 1、1.0098）より大きい。
    - 上乗せの大部分（94%）はfeaから来る。feaの上乗せが9.4%と大きく（λ4e-4のseed 0で8.4%、λ1e-4のseed 1で7.8%）、理想のビットに占めるfeaの割合も21.1%と大きい（λ4e-4で14.3%、λ1e-4で9.7%）。
  - 24本のうち16本が終わった。e077bの次は、FMpT（λ16e-4・seed 0）で、いま空きの確かめをしている。e077cのFM（λ1e-4・seed 0）は、まだ空きを待っている。
  - 出力：[`e077_lambda_describe_lmb0.0016_FM_seed0.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FM_seed0.txt)（`python -I e077_lambda_describe.py 0.0016`。FMのrunのビット/個の表は、その場のスクリプトで足した）。
- 2026-12-24 06:10、第2段の評価の17本目（FMpT、λ16e-4・seed 0）が06:03に終わった（[mkgv1nf2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mkgv1nf2)、2026-12-23 18:48:11〜、11.2時間。100シーンが揃っている。W&Bはfinished）。
  - 記述（判定は24本が揃ってから）。正はFMpTのほうが少ない。主な記号のビット＋Tokenのビット：
    | FMpT vs FM（H77-Tの比べ） | 理想のビット | 実際のビット | fea / feq / geo（理想） |
    |---|---|---|---|
    | λ16e-4・seed 0 | +0.821 ± 0.018%（100/100、合計+0.818%） | +0.795 ± 0.018%（100/100、合計+0.791%） | +1.170% / +1.434% / +0.569% |
    | λ4e-4・seed 0 | +0.813 ± 0.020%（100/100、合計+0.816%） | +0.792 ± 0.020%（100/100、合計+0.795%） | +1.234% / +1.192% / +0.481% |
    | λ4e-4・seed 1 | +0.760 ± 0.019%（100/100、合計+0.793%） | +0.739 ± 0.018%（100/100、合計+0.771%） | +1.316% / +1.140% / +0.392% |
    | λ1e-4・seed 1 | +0.768 ± 0.022%（100/100、合計+0.798%） | +0.748 ± 0.022%（100/100、合計+0.775%） | +1.279% / +1.084% / +0.352% |
    - λ4e-4とλ1e-4の行は、前の出力（[`e077_lambda_describe_lmb0.0004.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0004.txt)と[`e077_lambda_describe_lmb0.0001_FDrpT_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FDrpT_seed1.txt)）から写した。
    - FMpTの減り方は、ここまでの3つのλで同じくらい（0.76〜0.82%）。λ16e-4では、feqとgeoの減りが大きく、feaの減りが小さい。
  - ビット/個：FMpTは、主な記号の理想のビットが61.636、実際のビットが62.960、Tokenが0.0082で、合わせて理想が61.644、実際が62.968である（FMは62.152と63.470）。
    - Tokenのビット/個は、λ4e-4のFMpTと同じ0.0082である。Tokenのビットの割合（シーンの平均）は0.0153%で、主な記号のビットが少ないぶん、λ4e-4（0.0109%）とλ1e-4（0.0081%）より大きい。
  - 実際のビット／理想のビットの比：feaが1.0957、feqが1.0032、geoが1.0014だった（同じλ・seedのFMで1.0944、1.0031、1.0013）。
  - 評価は11.2時間で、これまでのFMpT（6.0〜8.5時間）より長かった。e074c・e074d・e084・e085（E085のMの評価は16:53〜）の4つのqueueと一緒に動いた。
  - 24本のうち17本が終わった。e077bの次は、FDpT（λ16e-4・seed 0）で、06:06:48に始まった（[7apijj2w](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7apijj2w)）。e077cのFM（λ1e-4・seed 0）は、まだ空きを待っている（06:09:07の確かめはwait）。
  - 出力：[`e077_lambda_describe_lmb0.0016_FMpT_seed0.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FMpT_seed0.txt)（`python -I e077_lambda_describe.py 0.0016`。FMとFMpTのビット/個の表は、その場のスクリプトで足した）。
- 2026-12-24 12:05、FDpT（λ16e-4・seed 0）の評価が、2回とも結果を出さずに終わった。queue_E077b.shはこれを飛ばして、次のFDrpT（λ16e-4・seed 0）へ進んだ。
  - 1回目（[7apijj2w](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7apijj2w)、06:06:48〜11:32）：3.5 GBの上限を超えて止まった（CUDA out of memory）。
    - 止まった所：`gsclab.fcgs_entropy.prepare`の中の、feaの潜在の量子化（FCGSの`quantize`）である。PyTorchが2.48 GiBを持っている所へ、さらに960 MiBを求めた。960 MiBは、N×256のfloatの配列で、Nは約983,040（その部分のfeaの行）にあたる。
    - FCGSの`quantize`は、入力と、入力/Qと、丸めた値の3つのN×256の配列を、同時に持つ（この部分で約2.8 GiB）。
    - λ16e-4では、feaの行の割合が大きい（シーンの平均で88.9%、最大で98.0%。λ4e-4では74.1%と90.0%）。そのため、1つの部分のfeaの行が約98万になる。
    - feaとfeqの行数は、同じλなら、armとseedによらず、100シーンすべてで同じである（maskは公開のネットワークのもの）。FMとFMpTは、同じ部分を3.5 GBで通った。FDpTは、その他に持つもののぶん多く、上限を超えたと見ている（確かめてはいない）。
  - 2回目（[0npcqr2t](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0npcqr2t)、11:38:49〜）：同じコードなので、同じ部分でまた止まるはずだった。直しを入れた後、11:57:42に手で止めた（SIGTERM。台帳ではrc −15）。12-21のFM（λ1e-4・seed 0）の2回目（ke3co0l0）と同じ扱いである。
  - 直し（値を変えない頑健さの直し。3223451）：`prepare`の量子化を、`_quantize_rows`に変えた。lat_qと、3つのhyperpriorの記号に使う。
    - 網と丸め（round(x/Q)·Q。値ごとの計算）を、行の塊（NET_CHUNK＝131,072行）ごとに、1つの配列へ書く。
    - FCGSのclamp（丸めた値すべての平均±15,000Q）は、配列全体から出した上下限で、塊ごとに当てる。
    - 値は一字一句同じである。2つの確かめをした：
      - CPUのテスト：FCGS自身のquantizeとclampと比べた。複数の塊、ちょうど1つの塊、0行、Qが1と0.37、clampが効く値を含む。塊ごとの平均でclampする素朴な形は、このテストで落ちる。
      - GPUの確かめ：FCGSのλ16e-4のネットワークで、値が一致した。
    - メモリ：GPUの確かめで、12万行（32,768行の塊）での山が、360.7 MiBから181.2 MiBに下がった。983,040行（131,072行の塊）なら、約2.95 GiBから約1.19 GiBになる見込みである。
    - E074・E084・E085のqueueの次のjobも、この`prepare`を使う（値は同じ）。
  - 回し直し：12-17 06:11の決まりは「上限を超えた評価はもう1回試し、それでもだめなら飛ばして、後で4 GBで回し直す」だった。12-21のFMのとき（e077c）と同じく、上限を超えた所の山がなくなったので、3.5 GBで回し直す。
    - 新しいqueue `e077d`（[`scripts/train/queue_E077d.sh`](../../scripts/train/queue_E077d.sh)）が、queue_E077b.shと同じ命令と設定（gsclab.launch、3.5 GB、2回まで）で、FDpT（λ16e-4・seed 0）を回す。GPUの順番では、e077cのすぐ後ろに置いた。
    - e077dは、終わったときにqueue_E077b.shとqueue_E077c.shのどちらも動いていなければ、ノートの集計の節を書く。
  - queue_E077b.shの次のFDrpT（λ16e-4・seed 0）は、直したコードで12:02:13に始まった（[nef05rm5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nef05rm5)。launch.jsonのcommitは3223451）。止まった部分を通れば、直しが本番の大きさで効いたことになる。
  - 24本のうち17本が終わった。残りは7本：e077bの5本（FDrpTのseed 0と、λ16e-4のseed 1の4本）、e077cのFM（λ1e-4・seed 0）、e077dのFDpT（λ16e-4・seed 0）。
  - 出力：[`qrows_gpu_check.txt`](../../scripts/analysis/hand_probes/E077/qrows_gpu_check.txt)（[`qrows_gpu_check.py`](../../scripts/analysis/hand_probes/E077/qrows_gpu_check.py)。上限1 GB、予約は`logs/gpu_reservations/qrows.json`）。
- 2026-12-25 00:33、第2段の評価の18本目（FDrpT、λ16e-4・seed 0）が00:28に終わった（[nef05rm5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nef05rm5)、12-24 12:02:13〜、12.4時間。100シーンが揃っている。W&Bはfinished）。
  - 直しの本番の大きさでの確かめ：直したコード（3223451）で、FDpTが止まった部分を含む100シーンすべてを、3.5 GBの枠の中で通った。fea・feq・geoの行数は、100シーンすべてでFMと同じだった（FMpTも同じ）。
  - 記述（判定は24本が揃ってから）。正は左のarmのほうが少ない。主な記号のビット＋Tokenのビット：
    | 比べ（λ16e-4・seed 0） | 理想のビット | 実際のビット | fea / feq / geo（理想） |
    |---|---|---|---|
    | FDrpT vs FMpT | −0.031 ± 0.012%（32/100、合計+0.015%） | −0.027 ± 0.012%（34/100、合計+0.018%） | +1.110% / −0.242% / −0.342% |
    | FDrpT vs FM | +0.791 ± 0.021%（100/100、合計+0.833%） | +0.768 ± 0.020%（100/100、合計+0.809%） | +2.268% / +1.195% / +0.230% |
    - FDrpT vs FMpTは、λ4e-4（2つのseedの平均−0.122%）やλ1e-4（−0.149%）より0に近い。シーンの平均は少し負で、合計は少し正である。ビットの多いシーンほど、FDrpTの節約が大きい。
    - streamごとでは、FDrpTはfeaで1.110%少なく、feqとgeoで多い。feaの形は、λとseedで違う（λ1e-4のseed 0は+0.215%、seed 1は−0.485%）。
    - FDpTを含む比べ（H77-DのFDpT vs FMpTとFDpT vs FDrpT）は、e077dのFDpT（λ16e-4・seed 0）が終わってから出る。
  - ビット/個：FDrpTは、主な記号の理想のビットが61.627、実際のビットが62.949、Tokenが0.0082で、合わせて理想が61.635、実際が62.957である（FMpTは61.644と62.968、FMは62.152と63.470）。
  - 実際のビット／理想のビットの比：feaが1.0969、feqが1.0032、geoが1.0014だった（FMpTは1.0957、1.0032、1.0014、FMは1.0944、1.0031、1.0013）。Tokenのビットの割合（シーンの平均）は0.0153%で、FMpTと同じである。
  - 評価は12.4時間だった（λ16e-4のFMpTは11.2時間）。
  - 24本のうち18本が終わった。e077bの次は、FM（λ16e-4・seed 1）で、00:31:05に始まった（[rzjp15uw](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rzjp15uw)）。e077c（FM、λ1e-4・seed 0）とe077d（FDpT、λ16e-4・seed 0）は、空きを待っている。
  - 出力：[`e077_lambda_describe_lmb0.0016_FDrpT_seed0.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FDrpT_seed0.txt)（`python -I e077_lambda_describe.py 0.0016`。ビット/個の表と、FMとの行の一致は、その場のスクリプトで足した）。
- 2026-12-25 07:17、第2段の評価の19本目（FM、λ16e-4・seed 1）が07:11に終わった（[rzjp15uw](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rzjp15uw)、00:31:05〜、6.7時間。100シーンが揃っている。W&Bはfinished）。
  - 記述（λ16e-4・seed 1のTokenのarmはまだ無いので、armどうしの比べはない）：主な記号の理想のビットは61.986ビット/個、実際のビットは63.301ビット/個である（seed 0は62.152と63.470）。
  - FMのseed 1 vs seed 0（λ16e-4、同じ行の理想のビット。正はseed 1のほうが少ない）：+0.318 ± 0.020%（96/100、合計+0.267%）。
    - streamごとでは、feaが+1.760%（100/100、合計+1.608%）、feqが+0.012%（41/100）、geoが−0.044%（38/100）である。seedの違いは、ほとんどfeaから来る。
    - 同じ比べは、λ4e-4で+0.119 ± 0.018%（77/100、合計+0.079%）だった。判定はarmどうしを同じseedで比べるので、この違いはarmの比べには直接入らない。
  - 行の数とガウシアンの数は、全シーン・全streamでseed 0のFMと同じだった。
  - 実際のビット／理想のビットの比は1.0212で、seed 0と同じだった（feaが1.0961、feqが1.0030、geoが1.0012。seed 0は1.0944、1.0031、1.0013）。
  - 評価は6.7時間だった（seed 0も6.7時間）。
  - 24本のうち19本が終わった。e077bの次はFMpT（λ16e-4・seed 1）で、いま空きの確かめをしている（07:15:10に1回目を通った）。そのあと、FDpTとFDrpT（λ16e-4・seed 1）が続く。e077c（FM、λ1e-4・seed 0）とe077d（FDpT、λ16e-4・seed 0）は、空きを待っている。
  - 出力：[`e077_lambda_describe_lmb0.0016_FM_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FM_seed1.txt)（`python -I e077_lambda_describe.py 0.0016`。FMのrunのビット/個の表、行の一致、streamごとのseedの違いは、その場のスクリプトで足した）。
- 2026-12-25 17:25、12-25の17:02から17:09の間に、マシンが再起動した（12-03、12-11、12-18に続いて4回目）。07:17:49に始まったFMpT（λ16e-4・seed 1、[1ryl3vhd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1ryl3vhd)）が、約9.7時間で止まった（seed 0は11.2時間）。評価の途中の結果は残っていない。
  - 出力（launch.json・stdout.log）は、`logs/failed_runs/E077/`へ移した。24本のうち終わった19本には、影響がない。
  - e077bは、始め直すと一覧を最初から見直し、結果の無い評価を順に回す。前に2回失敗して飛ばした2本も、直したコード（43e4a24の`encode_mixed`、3223451の塊ごとの量子化）でここに入る。
    - 17:22:43に、FM（λ1e-4・seed 0、[6dmbztam](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6dmbztam)）が始まった。続きは、FDpT（λ16e-4・seed 0）、FMpT・FDpT・FDrpT（λ16e-4・seed 1）の順である。
    - この2本はe077cとe077dの仕事と同じである。同じ出力を2つのランチャーが同時に回すことは、`launch.lock`で防がれている。e077cとe077dは、結果があれば、枠を取った後にすぐ終わる。
  - 残りは5本で、前と同じ速さなら、12-27の夜に揃う。
- 2026-12-25 18:02 の追記（評価の仕組みの変更。数字は変わらない）：
  - 取っておくシーンの評価は、終わったシーンの記録を、出力のフォルダの`scenes.jsonl`に残し、止まっても次のシーンから続くようにした（`gsclab.scene_store`。確かめたことは[研究ログ](../research_log/2026-12-25_reboot_speed.md)）。
  - キューの2本目（FDpT、λ16e-4・seed 0）から、この仕組みで走る。いまのFM（λ1e-4・seed 0、6dmbztam）は、前のコードで始まった。設定・コード・重み・シーンの一覧が違えば、前の記録は使わない。
- 2026-12-26 00:14、第2段の評価の20本目（FM、λ1e-4・seed 0）が00:12に終わった（[6dmbztam](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6dmbztam)、12-25 17:22:43〜、6.8時間。100シーンが揃っている）。これでλ1e-4は、4つの腕の2つのseedが全部揃った。
  - 記述（λ1e-4、2つのseedの平均、主な記号の実際のビット。正は前の腕のほうが少ない）：

    | 比べ | 平均 ± SE（正のシーン） | seed 0 / seed 1 |
    |---|---|---|
    | FMpT vs FM | +0.771 ± 0.021%（100/100） | +0.794 / +0.748 |
    | FDpT vs FM | +0.665 ± 0.022%（100/100） | +0.696 / +0.634 |
    | FDrpT vs FM | +0.624 ± 0.022%（100/100） | +0.649 / +0.600 |
    | FDpT vs FMpT | −0.107 ± 0.003%（0/100） | −0.099 / −0.115 |
    | FDpT vs FDrpT | +0.041 ± 0.003%（94/100） | +0.047 / +0.034 |
    | FDrpT vs FMpT | −0.148 ± 0.003%（0/100） | −0.146 / −0.149 |

  - 読み（判定ではない。判定は24本が揃ってから）：λ1e-4では、部分ごとのTokenは主な記号を約0.8%減らす。しかし、Tokenと組んでも、辞書の形（学んだFDpT、乱数で固定したFDrpT）は、同じ大きさのMLP（FMpT）に、どちらのseedでも負けている。
  - FMのseed 1 vs seed 0（理想のビット）：+0.073 ± 0.018%（65/100、合計+0.054%）。streamごとでは、feaが+1.287%（100/100）、feqが−0.024%（44/100）、geoが−0.062%（27/100）で、違いはほとんどfeaから来る（λ16e-4と同じ）。
  - 主な記号は、理想のビットで117.968ビット/個、実際のビットで119.124ビット/個（seed 1は117.903と119.055）。行の数とガウシアンの数は、全シーン・全streamでseed 1と同じだった。
  - 24本のうち20本が終わった。残りは4本：FDpT（λ16e-4・seed 0。次に始まる。評価の途中の記録を残す新しい仕組みの、最初の本番になる）と、FMpT・FDpT・FDrpT（λ16e-4・seed 1）。
  - 出力：[`e077_lambda_describe_lmb0.0001_FM_seed0.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0001_FM_seed0.txt)（ビット/個、行の一致、streamごとのseedの違いは、その場のスクリプトで足した）。
- 2026-12-26 08:26、第2段の21本目（λ16e-4・seed 0のFDpT、heldout100b）が08:23に終わった（[pw8tpe5p](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pw8tpe5p)、00:21:23〜、8.0時間。W&Bでも`finished`）。前に2回メモリが足りずに落ちた評価で、区切って量子化する形（3223451）で最後まで回った。記述である。
  - λ16e-4・seed 0の4本がそろった。Tokenのビットを足した主な記号（シーンごとの平均 ± SE）：

    | 比べ | 理想のビット | 実際のビット |
    |---|---|---|
    | FDpT vs FM | +0.790 ± 0.021%（100/100） | +0.766 ± 0.021%（100/100） |
    | FDpT vs FMpT | −0.031 ± 0.013%（30/100） | −0.029 ± 0.013%（30/100） |
    | FDpT vs FDrpT | −0.001 ± 0.003%（51/100） | −0.002 ± 0.003%（47/100） |

  - 読み（判定ではない）：λ16e-4でも、Tokenは主な記号を約0.8%減らす。学んだ辞書は、乱数で固定した表と差がなく、同じ大きさのMLPにわずかに負ける。3つのλで、同じ向きである。
  - streamごとには打ち消し合いがある。FDpT vs FMpTは、feaで+1.208%、feqで−0.282%、geoで−0.365%。FDrpT（乱数の表）も同じ形（+1.110・−0.242・−0.342%）なので、違いは学んだ中身ではなく、読み出しの形から来ている。
  - 24本のうち21本が終わった。残りは、λ16e-4・seed 1のFMpT・FDpT・FDrpTである。
  - 出力：[`e077_lambda_describe_lmb0.0016_FDpT_seed0.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FDpT_seed0.txt)。
- 2026-12-26 16:12、第2段の22本目（λ16e-4・seed 1のFMpT、heldout100b）が16:03に終わった（[cyh0n84m](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cyh0n84m)、08:30:14〜、7.6時間）。記述である。
  - Tokenのビットを足した主な記号（シーンごとの平均 ± SE）、FMpT vs FM：

    | seed | 理想のビット | 実際のビット |
    |---|---|---|
    | 0 | +0.821 ± 0.018%（100/100） | +0.795 ± 0.018%（100/100） |
    | 1 | +0.901 ± 0.021%（100/100） | +0.870 ± 0.020%（100/100） |
    | 2本の平均 | +0.861 ± 0.018%（100/100） | +0.832 ± 0.017%（100/100） |

  - 読み（判定ではない）：λ16e-4のTokenの得は、seedが変わっても残る。streamごと（seed 1、理想のビット）は、feaで+1.538%、feqで+1.397%、geoで+0.583%。
  - 24本のうち22本が終わった。残りは、λ16e-4・seed 1のFDpTとFDrpTである。
  - 出力：[`e077_lambda_describe_lmb0.0016_FMpT_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FMpT_seed1.txt)。
- 2026-12-27 01:04、第2段の23本目（λ16e-4・seed 1のFDpT、heldout100b）が00:58に終わった（[psdd3143](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/psdd3143)、12-26 16:12:16〜、8.8時間）。記述である。
  - Tokenのビットを足した主な記号（シーンごとの平均 ± SE、実際のビット）：

    | 比べ | seed 0 | seed 1 | 2本の平均 |
    |---|---|---|---|
    | FDpT vs FM | +0.766 ± 0.021%（100/100） | +0.664 ± 0.028%（100/100） | +0.715 ± 0.023%（100/100） |
    | FDpT vs FMpT | −0.029 ± 0.013%（30/100） | −0.207 ± 0.014%（10/100） | −0.118 ± 0.012%（14/100） |

  - 読み（判定ではない）：λ16e-4の2本目でも、学んだ辞書は、同じ大きさのMLPより良くない。streamごとの差（FDpT vs FMpT、理想のビット）は、feaでseedごとに符号が変わり（+1.208 → −0.910%）、feqはどちらも−0.282%、geoは−0.365 → +0.002%。
  - 24本のうち23本が終わった。残りは、λ16e-4・seed 1のFDrpTだけである（01:03に始まった）。
  - 出力：[`e077_lambda_describe_lmb0.0016_FDpT_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FDpT_seed1.txt)。
- 2026-12-27 13:36、第2段の24本目（λ16e-4・seed 1のFDrpT、heldout100b）が13:30に終わった（[irzno3fm](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/irzno3fm)、01:03:17〜、12.4時間）。これで24本が揃い、キューは13:31:04に終わった。記述である。
  - Tokenのビットを足した主な記号（シーンごとの平均 ± SE、実際のビット）：

    | 比べ | seed 0 | seed 1 | 2本の平均 |
    |---|---|---|---|
    | FDrpT vs FM | +0.768 ± 0.020%（100/100） | +0.659 ± 0.028%（100/100） | +0.714 ± 0.023%（100/100） |
    | FDpT vs FDrpT | −0.002 ± 0.003%（47/100） | +0.005 ± 0.003%（56/100） | +0.002 ± 0.002%（56/100） |
    | FDrpT vs FMpT | −0.027 ± 0.012%（34/100） | −0.213 ± 0.013%（9/100） | −0.120 ± 0.012%（15/100） |

  - 出力：[`e077_lambda_describe_lmb0.0016_FDrpT_seed1.txt`](../../scripts/analysis/hand_probes/E077/e077_lambda_describe_lmb0.0016_FDrpT_seed1.txt)。

## 結論

（2026-12-27 13:36 UTC。第2段の24本が揃い、事前に固定した基準を、集計のコードがそのまま当てた。数字は下の「第2段の集計」。heldout100bの100シーンの全部分、λ 3つ × seed 2つ）

- **H77-T（Tokenの効き目）は成り立つ。** 部分ごとに、streamあたり2,064ビットのTokenを足したMLP（FMpT）は、FMより、Tokenのビットを引いたあとで+0.813 ± 0.018%少ない（算術符号の実際のビットでは+0.790%）。3つのλで+0.790 / +0.786 / +0.861%で、どのseedでも同じ向きである。
- **H77-D（Tokenと組んだ辞書の形の効き目）は成り立たない。**
  - 学んだ辞書は、同じ大きさのMLPに−0.113 ± 0.005%で負ける（3つのλのどれでも負ける）。
  - 乱数で固定した表には+0.019 ± 0.002%しか勝たない。基準1〜3は通るが、基準4（0.5%）には遠い「小さな効き目」である。λ16e-4では、差がない。
- 事前に固定した書き方のとおり、**「部分ごとのToken（固有）と共有の成分の組み合わせは効くが、辞書の形は効かない」**と記録する。
- 辞書の主題にとっての意味：
  - [E069](E069_fcgs_dictionary.md)では、Tokenなしで、学んだ辞書は同じ大きさのMLPと同じ働きしかしなかった。このノートでは、シーンの側からTokenで引き方を変えられるようにしても、同じだった。外の辞書の項目が「何を覚えているか」は、FCGSのビットにほとんど関係しない。
  - 効くのは、シーンに固有の情報である。ただし、送る符号（主な記号の約0.015%のビット）で伝えられる分は0.8%にとどまる。復号済みの行を読む形（[E084](E084_fcgs_memory_form.md)）は、devで約4.2%、その頭を作り直した形（[E091](E091_fcgs_error_memory.md)・[E092](E092_fcgs_combined_head.md)）は、devの引いた行で20%前後減らす。こちらは、何も送らない。
- 次（事前の「その後」は、「[E074](E074_fcgs_geo_context.md)の文脈（V\*）とTokenを合わせた形を、別のノートで登録する」である）：
  - 登録するかどうかは、E074の第2段（取っておくシーンの評価が進行中）と、[E093](E093_fcgs_learning_head.md)の判定が出てから決める。ここでは登録しない。事前の「その後」から外れるので、理由を書いておく。
  - 理由：いまの系（記憶を読む頭）は、その2つにあたるものを、別の形で持っている。V\*が読む「復号済みの位置のようす」は、頭の入力（K・G）にある。Tokenの役目（シーンに合わせること）は、E093の、復号しながらの学びが受け持つ。E091の下見では、この頭に対しては、符号器が直しを送る形は割に合わず、少数の共通の向きの係数（シーンの符号）の得は0.2ポイント未満だった。
  - だから、V\*とTokenをFMの上で合わせても、いまの系の答えにはならない見込みである。E093の「学び続ける形」が成り立たなかったときは、「固定の頭＋Token」を、改めて候補にする。
- 限界：土台は1つ（FCGS）、データは1つ（DL3DV）である。heldout100bは、この判定で使い切った。

## 結果

<!-- results:start -->
### 第1段の集計（`python -m gsclab.analysis.fcgs_token` が自動生成。devの20シーン、全部分、λ4e-4。主な記号の理想のビット＋Tokenのビット、%）

揃ったrun：FM s0、FM s1、FD s0、FD s1、FDr s0、FDr s1、FMpT s0、FMpT s1、FDpT s0、FDpT s1、FDrpT s0、FDrpT s1、FMt s0

| 比べ | 主な記号＋Token | fea | feq | geo |
|---|---|---|---|---|
| FMt vs FM（seed 0） | +0.712 ± 0.053 (20/20) | +1.141 | +0.860 | +0.511 |
| FMt vs FMpT（seed 0） | −0.047 ± 0.039 (7/20) | −0.054 | −0.192 | +0.039 |
| FMpT vs FM（seed 0） | +0.759 ± 0.041 (20/20) | +1.195 | +1.050 | +0.472 |
| FMpT vs FM（seed 1） | +0.764 ± 0.043 (20/20) | +1.307 | +1.132 | +0.387 |
| FDpT vs FMpT（seed 0） | −0.092 ± 0.007 (0/20) | +0.823 | −0.177 | −0.263 |
| FDpT vs FMpT（seed 1） | −0.122 ± 0.010 (0/20) | −0.423 | −0.247 | +0.026 |
| FDpT vs FDrpT（seed 0） | −0.041 ± 0.005 (0/20) | −0.050 | −0.014 | −0.056 |
| FDpT vs FDrpT（seed 1） | +0.074 ± 0.007 (20/20) | +0.752 | −0.011 | −0.043 |
| FD vs FM（seed 0） | −0.068 ± 0.009 (1/20) | +0.619 | −0.185 | −0.163 |
| FD vs FM（seed 1） | −0.166 ± 0.011 (0/20) | −0.429 | −0.289 | −0.030 |
| FD vs FDr（seed 0） | −0.027 ± 0.004 (2/20) | −0.027 | +0.003 | −0.047 |
| FD vs FDr（seed 1） | +0.026 ± 0.014 (16/20) | +0.578 | −0.072 | −0.054 |

- FMtのTokenのビットの割合（シーンの平均）：0.0014%。

- 第1段の読み方（事前に固定）：A（FMt vs FM +0.712% ± 0.053）成り立つ、B（FMt vs FMpT −0.047%）成り立たない、P（FMpT vs FM、seedの平均 +0.761% ± 0.041）成り立つ。→ 第2段は「学ばずに足すToken」（FMpT・FDpT・FDrpT）。


### 第2段の集計（`python -m gsclab.analysis.fcgs_token` が自動生成。heldout100bの全部分。主な記号のビット＋Tokenのビット、%。事前に固定した基準をそのまま当てる）

復号の確かめ（λ4e-4・seed 0、devの最初の3シーンの最初の部分）：FMpT 一致、FDpT 一致、FDrpT 一致

揃ったrun（λごとに8本：FM・FMpT・FDpT・FDrpT × seed 0・1）：0.0001 8/8、0.0004 8/8、0.0016 8/8

節約（理想のビット。シーンごとにλとseedで平均。1〜4：平均 > 2 SE、1シーン抜きの最小 > 0、λごとの平均 > 0、平均 ≥ 0.5%）：

| 比べ | シーン | 平均 ± SE | 1シーン抜きの最小 | λ 1e-4 / 4e-4 / 16e-4 | 1 2 3 4 | 判定 |
|---|---|---|---|---|---|---|
| FMpT vs FM | 100 | +0.813 ± 0.018 | +0.807 | +0.790 / +0.786 / +0.861 | ○○○○ | 成り立つ |
| FDpT vs FMpT | 100 | −0.113 ± 0.005 | −0.115 | −0.108 / −0.110 / −0.122 | ×××× | 成り立たない |
| FDpT vs FDrpT | 100 | +0.019 ± 0.002 | +0.019 | +0.042 / +0.012 / +0.004 | ○○○× | 小さな効き目 |

- **H77-T**（FMpT vs FM）：成り立つ
- **H77-D**（FDpT vs FMpT と FDpT vs FDrpT）：成り立たない

記述（判定に使わない）：同じ節約の、算術符号のビット・streamごと・seedごと：

| 比べ | 量 | 平均（%） | λ 1e-4 / 4e-4 / 16e-4 |
|---|---|---|---|
| FMpT vs FM | 主な記号＋Token（算術符号） | +0.790 | +0.771 / +0.766 / +0.832 |
| FMpT vs FM | fea（理想） | +1.297 | +1.261 / +1.275 / +1.354 |
| FMpT vs FM | feq（理想） | +1.225 | +1.094 / +1.166 / +1.416 |
| FMpT vs FM | geo（理想） | +0.469 | +0.395 / +0.436 / +0.576 |
| FMpT vs FM | seed 0（理想） | +0.815 | +0.812 / +0.813 / +0.821 |
| FMpT vs FM | seed 1（理想） | +0.810 | +0.768 / +0.760 / +0.901 |
| FDpT vs FMpT | 主な記号＋Token（算術符号） | −0.111 | −0.107 / −0.107 / −0.118 |
| FDpT vs FMpT | fea（理想） | +0.315 | +0.642 / +0.153 / +0.149 |
| FDpT vs FMpT | feq（理想） | −0.230 | −0.205 / −0.203 / −0.282 |
| FDpT vs FMpT | geo（理想） | −0.153 | −0.155 / −0.121 / −0.182 |
| FDpT vs FMpT | seed 0（理想） | −0.074 | −0.097 / −0.094 / −0.031 |
| FDpT vs FMpT | seed 1（理想） | −0.152 | −0.118 / −0.127 / −0.212 |
| FDpT vs FDrpT | 主な記号＋Token（算術符号） | +0.018 | +0.041 / +0.012 / +0.002 |
| FDpT vs FDrpT | fea（理想） | +0.384 | +0.778 / +0.323 / +0.052 |
| FDpT vs FDrpT | feq（理想） | −0.022 | +0.001 / −0.022 / −0.045 |
| FDpT vs FDrpT | geo（理想） | −0.034 | −0.059 / −0.043 / −0.001 |
| FDpT vs FDrpT | seed 0（理想） | +0.005 | +0.050 / −0.034 / −0.001 |
| FDpT vs FDrpT | seed 1（理想） | +0.033 | +0.034 / +0.057 / +0.008 |

- FMpTのTokenのビットの割合（シーン・λ・seedの平均）：0.0114%。

- FDpTのTokenのビットの割合（シーン・λ・seedの平均）：0.0114%。

- FDrpTのTokenのビットの割合（シーン・λ・seedの平均）：0.0114%。
<!-- results:end -->
