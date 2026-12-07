# E068：最終の評価 — 取っておいた10シーンで、最終の方法（O3 ＋ A ＋ 学習を変えない容器）を確かめる

- 作成：2026-12-07 15:00（目的・仮説・判定基準・手順は、実装と実行の前に固定） / 状態：事前登録
- 位置付け：
  - 最終の方法は、次の3つを重ねたもの。
    - O3（Orbit-T。E011〜E013）。
    - Aの段（2,500回、学習率を1/100まで下げる。E052・E054）。
    - 学習を変えない符号化の容器（`gsclab.models.cosa_stack`、headはP3(8)。E062・E065）。中身は、E057の座標の符号器、E059の寄せ、E056のmaskの符号器、ReCo-Pのステップ。
  - 学習する部分は、[E066](E066_stack_on_gm.md)の分岐でO3（＋ A）に決めた（GMは入れない）。
  - [E054](E054_anneal_recipe.md)の規則（H54成立）により、比べる相手もAの段の後で比べる。
  - 評価の分け方（[研究計画](../RESEARCH_PLAN.md)、事前に固定）で、新テーマの開発に使わなかった10シーンを、最終の評価にとっておいた。
    - Aの段と容器は、これらのシーンに一度も当てていない。開発は、counter・kitchen・bonsaiで行った。
    - Orbit-T（O3）は、このうち4シーン（playroom：E011・E012、room・garden・drjohnson：E013）で開発した。残りの6シーン（bicycle・flowers・stump・treehill・train・truck）では、[E023](E023_orbit_heldout.md)で、O3のO0に対するPSNRの得は持ち越されなかった（mipnerf360 −0.06%、tandt +1.54%）。
    - そこで、O0との比べ（C）は、この2つの組に分けても書く。

## 方法

### シーン・レート・seed

| データセット | シーン | λ |
|---|---|---|
| mipnerf360 | bicycle・flowers・stump・treehill・room・garden | 0.0006・0.002・0.008 |
| tandt | train・truck | 0.001・0.004・0.016 |
| deep_blending | playroom・drjohnson | 0.001・0.004・0.016 |

- 符号化のseedは0と1。Scaffold-GSの段は、これまでと同じ、シーンごとの公式の15K（`outputs/scaffold15k`）を共有する。
- 系はO0（公式のCOSA、`scaffold_codec.train`）とO3（`gsclab.models.cosa_orbit`、回転 ＋ チャネル別ステップ）。設定は、データセットごとの`codec30k`。

### 30,000回のrun（既存 ＋ 新規36本）

| シーン | seed 0 | seed 1 |
|---|---|---|
| bicycle・flowers・stump・treehill・train・truck | E023 | **新規**（E068、O0・O3 × 3λ = 6シーンで36本） |
| room・garden・drjohnson | E013 | E013 |
| playroom | E011（O0のλ0.004はE001の`float_lmb0.004`） | E012（O0のλ0.004はE011の`float_lmb0.004_seed1`） |

- 既存のrunは、どれも同じ設定（`codec30k`、30,000回、そのseed）で、`checkpoints/final.pt`（Adamの状態つき）がある。O0は公式のコードのまま（submoduleは変えていない）。O3のモジュールは、11-06からいままで、学習に効く変更がない（11-10の変更は再開のときのゲージの読み込み、11-22の変更はGPUのメモリの上限だけ）。
- 新規のrunは、E023・E039と同じ手順（`gsclab.jobs cosa --variant float`、`--variant orbit`に`model.orbit_rotation=true model.orbit_channel_steps=true`、`train.seed=1`）。

### Aの段（120本）

- 上の120本（10シーン × 3λ × 2 seed × O0・O3）すべてを、E053と同じAの段で続ける（`gsclab.anneal_run`：2,500回、学習率をどの群も1/100まで指数で下げる、Adamを引き継ぐ、seedはそのまま、途中の評価なし）。
- 出力：`outputs/E068/<データセット>/<シーン>/{float|orbit}_lmb<λ>{|_rotsteps}_seed<s>_anneal`（元のrunの名前の付け方によらず、系・λ・seedで名前を揃える）。
- 実bitstreamに符号化し、復号して、テスト視点で評価する。台帳と`decode_check`を通す。

### 容器（60本）

- O3 ＋ Aの60本を、E066と同じ手順で符号化し直す（`gsclab.stack_recode --head p3 --exp E068`）。
  - E059の規則でLを選ぶ（L = 0・1・2でsideの容器を作り、一番小さいもの）。
  - 選んだLで寄せた状態に、ReCo-P/sのhead P3(8)を合わせ、容器を作る。α = 0.5、R = 2、βは3つのstreamのビットが寄せた状態のビットを超えないように解く（E065と同じ）。
  - 新しい復号器で容器を復号し、E062と同じ項目を確かめる。sideとstackを、テスト視点で評価する。
- 出力：`outputs/E068/E068/<データセット>/<シーン>/orbit_..._anneal/`（`stack_recode.json`、`scene_stack.bin`）。

### 指標と比べ

- サイズは実バイト（O0・O3は`len(scene.bin)`、容器は容器のバイト数。台帳の成分の和と一致すること）。画質は、テスト視点のPSNR・SSIM・LPIPS（COSAの`evaluate_views`の指標。テスト視点の取り方は、データセットごとに公式のまま）。
- 平均の曲線：データセットごとに、そのシーン × 2 seedの、λごとの平均（サイズと指標）。BD-rate（PSNR・SSIM・LPIPS、PCHIP、共通区間）とBD-PSNR。
- 同じサイズでの対応のある差：同じシーン・λ・seedの点の組ごとに、d = (PSNR_test − PSNR_ref) − k · ln(サイズ_test / サイズ_ref)。kは、比べる相手の、同じシーン・seedの曲線の、その点での局所の傾き。平均、SE、正の点の数、drop-oneの最小。
- 比べ：
  - S（容器の得）：O3 ＋ A ＋ 容器 vs O3 ＋ A。同じ学習済みのモデルの上の比べなので、学習の揺れは入らない。
  - C（最終の方法 vs 同じ手順の公式のCOSA）：O3 ＋ A ＋ 容器 vs O0 ＋ A。
  - 記述：
    - O3 ＋ A ＋ 容器 vs O0（30,000回、公式のまま）。
    - O3 ＋ A vs O0 ＋ A（Aの後のOrbit-Tの得）、O3 vs O0（30,000回）。
    - Aの得（O3 ＋ A vs O3、O0 ＋ A vs O0）。
    - 容器の内訳：side（寄せ ＋ E057 ＋ E056） vs O3 ＋ A、stack vs side（ReCo-P）、選ばれたL、streamごとのバイト。
    - シーンごとのBD-rate、Cの2つの組（Orbitを開発した4シーン、それ以外の6シーン）、符号化と復号の時間。

## 仮説と判定基準（事前に固定）

- **H68-S**（容器の得は、取っておいたシーンでも見える）：O3 ＋ A ＋ 容器 vs O3 ＋ Aで、次をすべて満たす。
  - 3つのデータセットのそれぞれで、平均の曲線のBD-rateが、PSNR < 0、SSIM ≤ 0、LPIPS ≤ 0。
  - 60点の同じサイズでの対応のある差が、平均 > 2 SE、かつ、どの1点を除いても平均 > 0。
  - 60本の容器すべてで、復号の確認（E062と同じ項目）が通る。
- **H68-C**（最終の方法は、同じ手順の公式のCOSAより良い）：O3 ＋ A ＋ 容器 vs O0 ＋ Aで、H68-Sと同じ3つの条件（確認は、O0 ＋ Aの60本の`decode_check`も含む）。
- 予想：
  - S：BD-rate −4〜−6%（開発用のAの後のrunで−5.01%、E066のR1）。60点のほとんどが正。H68-Sは成立すると見る。
  - C：PSNRでは、Orbit-Tの得は6シーンで0に近い（E023）ので、主に容器の得（−4〜−6%）になる。tandtでは、30,000回のO3がO0よりPSNRのBD-rateで+1.54%だったので、容器の得を一部打ち消す。SSIM・LPIPSは、Orbit-Tと容器の両方で負。H68-Cは成立すると見るが、tandtのPSNRが境目になりうる。点ごとの揺れ（Aの後で約0.07 dB、E053）から、60点の2 SEは約0.02 dB。

## その後（事前に固定）

- これは最終の評価で、結果を見た後に、方法も、判定の基準も変えない。成立・不成立にかかわらず、そのまま報告する。成り立たないデータセットや条件があれば、その事実と大きさを書く。
- 方法を変える実験をこの後に行うときは、新しく取っておくシーン（例：DL3DVの、どの学習にも使っていないシーン）を、先に決めてから行う。

## 実行

- 実装（判定基準の後）：
  - `gsclab.analysis.final_eval`：ジョブの一覧（30,000回の新規、Aの段、容器）と、このノートの結果の欄（S・C・記述）。
  - `gsclab.stack_recode`の`--exp`にE068を足す（headはP3(8)だけ）。
  - キュー：`scripts/train/queue_E068.sh`（tmux `e068`）。順番は、既存のrunのAの段（短い）→ 新規の30,000回 → その後のAの段。1本ずつ、`gsclab.gpuroom`で空きを確かめ、`GSCLAB_GPU_FRACTION`で上限を掛ける。止まったjobは、1.5 GB多くして1回だけやり直す。
  - 容器のprobe：`scripts/analysis/probe_E068.sh`（tmux `e068p`）。O3 ＋ Aのrunができるたびに、`gsclab.capped`で符号化し直す。枠は、anchorが24万個までのrunで4.5 GB、それより多いrunで8 GB（取っておいたシーンは、anchorが最大で約45万個。開発用は最大23.5万個）。
- 試し（判定に使わない。結果の数値は見ない。出力は消す）：
  - tandtのtrainと、deep_blendingのplayroomで、λ最大・seed 0のO0とO3に、Aの段を50回だけ、`data.resolution=4`で当てる。
  - O3の試しの出力に、容器の符号化（W&Bなし）を当てる。
  - 確かめるのは、データセットの読み込み、台帳と`decode_check`、容器の確認が通ることだけ。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E051のpart bの後、E046のpart aの前。E066の分岐で、E051はGPUの順番のまま回すと決めたので、その前には入れない。
- 見込みの時間：
  - 新規の30,000回36本：E023の同じシーン・系・λのrunの時間（1.8〜4.4時間）の合計で、約108時間。E023は2〜3本を並べて回したときの時間。
  - Aの段120本：E053の開発用のシーンでは、O3が5〜30分、O0が5〜10分だった。取っておいたシーンは大きいものが多いので、その約2倍と見て、約45時間。
  - 容器60本：E066では1本約9分だった。大きいシーンで約2倍と見て、約15〜20時間（probeの枠で、学習と並行して回る）。

## 経過

- 12-07 15:05、試しを手で始めた（probeの枠4.5 GB、`TRIAL_GB=4.5 scripts/train/trial_E068.sh`）。
- 実装：`gsclab.analysis.final_eval`（ジョブの一覧と結果の欄。テスト：120点がそれぞれ別のrunに対応する）、`gsclab.stack_recode --exp E068`、`scripts/train/trial_E068.sh`、`scripts/train/queue_E068.sh`、`scripts/analysis/probe_E068.sh`。GPUの順番の表に、E051のpart bの後として入れた。
- 12-07 15:23:50、試しが通った（tandtのtrainとdeep_blendingのplayroom、λ0.016・seed 0。Aの段を20回・1/4解像度で、O0・O3の4本とも、Aの段の報告、台帳、`decode_check`が通った。O3の2本の容器も、確認がすべて通った）。試しのrunは消し、ログだけを`outputs/E068/_trial/logs`に残した（数値は読んでいない）。
- 12-07 15:24:02、キュー（tmux `e068`）と容器のprobe（tmux `e068p`）を入れた。E051のpart bがGPUの空きを待っているので、その後に動く。
- 12-07 17:04、jobの順を、GPUの枠の小さい順にした（同じ枠の中は、このノートの表の順のまま）。
  - 理由：Aの段の一覧の最初が、bicycleの16.5 GBだった。キューは1本ずつ回るので、GPUがほぼ空くまで、全部のjobが待つことになる。小さい順なら、上位のキューが残す小さい空きでも進める。
  - 変えたのは`gsclab.analysis.final_eval`の`--jobs`の出力の順だけ（テストを足した）。jobの中身、判定、段の順（既存のrunのAの段 → 新規の30,000回 → そのAの段）は変えていない。
  - キューはGPUの空きを待っていて、jobもGPUの予約もなかった。そこでPIDで止め、17:04:12に入れ直した。最初のjobは、tandtのtrain（O3 λ0.001 seed 0、6.0 GB）である。試しは`outputs/E068/_trial/checked`があるので、もう一度は回らない。
- 12-07 17:38、**一時停止**。ユーザーから、DCAE型の辞書・共有の知識のテーマだけを進めてほしいと言われた。この実験は、テーマの外の方法（O3 ＋ A ＋ 学習を変えない容器）の最終の評価なので、止めた。
  - 止めたときの状態：キュー（tmux `e068`）と容器のprobe（tmux `e068p`）は、どちらもGPUの空きを待っていた。jobは1本も始まっておらず、GPUの予約もなかった。17:38:09にPIDで止めた。
  - 事前登録（仮説・判定基準・その後）は変えない。途中の結果はない。
  - 再開の方法：`scripts/train/tmux_run.sh e068 scripts/train/queue_E068.sh`と`scripts/train/tmux_run.sh e068p scripts/analysis/probe_E068.sh`。どちらも、終わったrunを飛ばして続きから回る。再開は、ユーザーが望んだとき。

## 結論

## 結果
