# E031：Set-R（2）— Orbit-Tの上で、描画MLPの行を有効なoffsetの順位で割り当て、slotを順位の順に詰める（段階B、room × 3レート × 2 seed、O3と比べる）

- 作成：2026-11-18 16:10（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（2026-11-18 16:44、**G31a不成立** → 段階Bは回さない）
- 位置付け：
  - [E030](E030_set_rank.md)（段階A）で、**G30a**が成立した。行をoffsetの順位に結ぶrendererは、playroomのScaffold-GS 15Kで公式から−0.067 dBだった（関門−0.10 dB）。
  - 段階Bでは、COSAの段（コーデック30K）で、符号化の得が取れるかを確かめる。
    - 復号器は有効なoffsetしか持たないので、ラベルは**有効なoffsetの中での順位**にする。
    - 有効なoffsetを順位の順にslotの先頭へ詰めると、maskのパターンは「先頭からK個」だけになる。公式の符号器（パターンの頻度表）のままで、maskの費用はH(K)になる。E002では、ラベルの情報 H(pattern) − H(K) が全体の1.5〜1.9%だった。
    - offsetの確率モデル（slotごとの平均とスケール）は、順位ごとの分布を学べる。順序の情報（E002の上限で全体の0.5〜1.7%）の一部が取れる。
  - 3案をまとめて改善するため、方法の形のOrbit-T（O3）の上に載せて、O3と比べる。E022（O3の上のReCo-S）と同じ形の判定にする。
  - シーンはroom（E013・E020〜E022と同じ）。playroomは高レート側の曲線が平らで、1 runの揺れがBD-rateで数%〜10%になる（E011・E019）。
- 心配なこと：COSAの段ではmaskが学習で変わる（mipnerf360の設定では25K iterで確定）。有効なslotが1つ切れるたびに、同じanchorでそれより後の順位のoffsetが、1つ上の行に移る。この揺れで画質が保てるか。

## 方法

### 段階B0：roomの順位のScaffold-GS 15K（1 run）

- E030と同じ`gsclab.models.scaffold_rank`で、room（seed 0）のScaffold-GS 15Kを作る。出力は`outputs/scaffold15k_rank/mipnerf360/room`。
- **G31a（関門）**：テストPSNR ≥ 公式のroomのScaffold-GS 15K（31.404 dB）− 0.10 dB = **31.304 dB**。
- 不成立なら段階Bは回さない。

### 段階B：コーデック30K（6 run）

| 系 | 中身 | run |
|---|---|---|
| O0 | 公式float | E013 |
| O3 | Orbit-T（学習する回転＋チャネル別ステップ） | E013 |
| OR | O3の設定＋`model.rank_renderer=true model.rank_canonical_order=true`。順位のScaffold-GS 15K（段階B0）から始める（`--variant orbit_rank --scaffold rank`） | **新規** |

- モデル：[`gsclab.models.cosa_orbit_rank`](../../src/gsclab/models/cosa_orbit_rank.py)（Orbit-Tを継承）。
  - 描画：MLPの行rを、そのanchorで順位rの有効なoffsetに割り当てる。有効でないoffsetは、その後ろに並ぶ（[`rank_labels.active_rank`](../../src/gsclab/models/rank_labels.py)。順位は、変位の決まった方向への射影の順、同点はslotの番号順）。学習中の「有効」は、COSAのstraight-throughのmaskの前向きの値。
  - 決まった順序：maskの確定（25K iter）の後、500 iterごとと圧縮の前に、有効なoffsetを順位の順にslot 0〜K−1へ移す。maskのロジットとAdamの状態も一緒に動かす（E014のSet-Tと同じ）。描画は変わらない。
  - 復号器と符号化の入れ物は公式のまま（Orbit-Tのゲージの畳み込みも同じ）。
- シーン：mipnerf360/room。λ = 0.0006、0.002、0.008。seed 0と1。新規は6 run（ほかに段階B0の1 run）。
- 新しいハイパーパラメータはない（詰め直しの間隔500はE014と同じ）。
- 実装の確認（テスト）：
  - offsetがすべて有効で、すでに順位の順に並んでいれば、描画は公式のrendererと完全に一致する。
  - anchorのslotを（offsetとmaskを一緒に）入れ替えても、同じGaussianの集合を描く（公式のrendererは変わる）。
  - 詰め直しの後、maskは「先頭からK個」になり、順位はslotの番号と同じになり、描画は変わらない。
  - 切り替えをすべて切ると、Orbit-Tと同じ描画になる。
- 試運転（2026-11-18 16:00、playroom、解像度1/4、E030の順位のScaffold-GS 15Kから、λ=0.004、O3＋順位の2つの切り替え、1,500 iter、maskの確定を1,000 iterに早め、詰め直しは250 iterごと、W&B・台帳なし、GPUメモリの上限0.2）：
  - 学習 → maskの確定と詰め直し → 圧縮 → 復号 → 評価が通った。
  - 台帳は`scene.bin`の4,447,687 Bの全体を覆った。
  - 復号したmaskは、166,778 anchorのすべてで「先頭からK個」だった。maskの費用は2.85 bits/anchorで、H(K)の2.82 bitsにほぼ等しい。
  - `decode_check`はOK。offsetは、slotの順では`final.pt`と違う（圧縮の前の詰め直しが`final.pt`の保存の後に起きるため）が、同じanchorの最も近い有効なoffsetとは半ステップ以内（E014・E015と同じ扱い）。

## 評価と判定基準（事前固定）

- 評価はE013・E020〜E022と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS
  - seedの平均で作った3点曲線どうしのBD-rate（PCHIP、共通区間）
  - seedのブートストラップ（2000回）の5〜95パーセンタイル
- **H31（Set-Rは、Orbit-Tに得を足す）**：OR vs O3について、次の3つをすべて満たす。乱数はseed 0。
  - PSNRのBD-rateが−2%以下
  - SSIMのBD-rateが0以下
  - LPIPSのBD-rateが0以下
- ORの6 runが揃った時点で判定する。外れ値は除外しない。

判定：

- 成立 → 「Set-R（順位のラベル＋決まった順序）は、Orbit-Tに得を足す」と記録する。次は、開発に使っていないシーンでの評価と、整数版（Phase 3）への組み込みを、別のノートで設計する。
- 不成立 → 記述の数字で、どこで失ったかを分けて記録する。
  - maskの費用が下がった（OR のmask bits/anchorがO3の0.6倍以下）のに不成立なら、「順位のラベルの揺れ（maskの切り替わり）か、anchorの集合の違いで、画質かほかのstreamを失った」と記録する。次のSetの形は別のノートで考える。
  - maskの費用が下がらなかったなら、実装を調べる（テストからは起きないはず）。

記述（判定に使わない。乱数はseed 2）：

- OR vs O0。
- λごとのPSNR・SSIM・LPIPS・サイズ・anchor数、mask bits/anchor、maskとoffsetと特徴の割合。
- 段階B0のScaffold-GS 15Kの値と、順位がslotの番号と違うoffsetの割合。
- `decode_check`（6 runすべて）。

## 実行

- tmux `e031`、[`scripts/train/queue_E031.sh`](../../scripts/train/queue_E031.sh)：段階B0 → G31a → 段階Bの6 run（seed 0の3つのλ、次にseed 1）を、1本ずつ。
- E023のプールとE029の調査の横で回す（E030と同じ仕組み）。
  - E029の調査が走っていないときに、プールの予約とGPUの使用量の両方に必要な量を足して21.5 GB以内なら始める（`gsclab.gpuroom`）。
  - 走っている間は`logs/gpu_reservations/e031.json`に予約し、プロセスのGPUメモリに上限をかける（環境変数`GSCLAB_GPU_FRACTION`）。
  - 段階B0（roomのScaffold-GS 15K、anchorはplayroomより多い）：予約9 GB、上限0.37（約8.8 GB）。段階Bの各run（roomのコーデックの段のピークは約6.3 GB）：予約8 GB、上限0.33（約7.9 GB）。
- 各runの後に`decode_check`と`gsclab.analysis.set_rank_codec`を回す。

## 結論（2026-11-18 16:48）

- **判定：G31a不成立 → 段階Bは回さない**（事前規則）。
  - roomの順位のScaffold-GS 15K（seed 0）：テストPSNR **31.194 dB**。関門は31.304 dB（公式31.404 dB − 0.10 dB）。
  - W&B：[E031 scaffold_rank（room）](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ogapm8lg)。16:11に始まり、16:44に終わった。
- 記述（判定に使わない）：

  | | 順位のラベル | 公式 | 差 |
  |---|---|---|---|
  | PSNR | 31.194 dB | 31.404 dB | −0.210 dB |
  | SSIM | 0.9225 | 0.9236 | −0.0011 |
  | LPIPS | 0.2042 | 0.2031 | +0.0011 |
  | anchors | 260,707 | 318,846 | −18.2% |

  - playroom（E030）の損は−0.067 dBだった。roomでは3倍になった。
- 判定の後の調べ（記述）：損の出どころ。
  - anchorの数は、最初の成長の時点から開く（2,000 iter：room 116,722対132,854、playroom 63,344対68,076）。15K iterの差は、room −18%、playroom −23%。
  - 公式のScaffold-GS 15Kでは、**offsetの半分ほどが初期値の0のまま一度も動かない**（room 55.2%、playroom 50.0%。anchorあたり10 slot中5.5と5.0）。そのslotの行は、そのanchorの特徴に対して不透明度 ≤ 0を出す。描画されないので勾配も来ない。slotの番号のおかげで、anchorごとに使うGaussianの数を変えられる（休ませたslotは、COSAの段でmaskが切る）。
  - 順位のラベルでは、0のままのoffsetは1.8%と0.8%しかない。行がoffsetの位置で決まるので、休んでいたoffsetにも、ほかのoffsetが動いたときに生きた行が回ってくる。休ませておけず、ほぼすべてのoffsetが使われる。
  - つまり、slotの番号には2つの役目がある。(1) 描画の行のラベル、(2) anchorごとに使う数を変えるための「休み」の印。順位のラベルは(1)を集合から決められるが、Scaffold-GSの段には(2)の仕組み（mask）がない。
- 次（設計のメモ、事前登録ではない）：
  - Setの次の形の候補は、Scaffold-GSの段から「生きているかどうか」を学ぶmaskを持たせ、生きたoffsetの中での順位をラベルにする形（休んだoffsetは順位の外に置く）。生きているかどうかを学ぶ信号（疎にする重み）という、新しいハイパーパラメータが要る。
  - Setの上限は全体の2〜3.5%と小さい。これまでの画質の損（0.07〜0.21 dB）は、roomの傾き（約1 dB / ln サイズ）では数%〜20%のサイズに当たり、上限を上回る。上の候補は、OrbitとReCoの判断（E023とPhase 3、E029とReCo-S2）の後に回す。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.set_rank_codec` が自動生成）

**段階B0（Scaffold-GS 15K、room、seed 0）**

| renderer | PSNR | SSIM | LPIPS | anchors | 順位がslotの番号と違うoffset | W&B |
|---|---|---|---|---|---|---|
| 順位のラベル（E031） | 31.194 | 0.9225 | 0.2042 | 260,707 | 89.3% | [W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ogapm8lg) |
| 公式（E000） | 31.404 | 0.9236 | 0.2031 | 318,846 | 83.5% | [W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/90os8aeu) |

- G31a（テストPSNR ≥ 31.304 dB）：**不成立** → 段階Bは回さない

<!-- results:end -->
