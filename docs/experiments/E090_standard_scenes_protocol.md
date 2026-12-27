# E090：標準のシーン（3DGSの公式の学習済みモデル）で、私たちの評価の道は、3DGSの論文の値を再現するか

- 作成：2026-12-20 06:13（目的・測り方・基準・読み方は、GPUのrunを回す前に固定） / 状態：事前登録
- 位置付け：
  - 計画では、最後の評価をDL3DV以外のデータセットでも行う（[RESEARCH_PLAN](../RESEARCH_PLAN.md)）。圧縮の論文が使う標準のシーンは、Mip-NeRF 360の9シーン、Tanks and Templesのtruck・train、Deep Blendingのdrjohnson・playroomである。
  - 入力は、3DGSの公式の学習済みモデル（30,000回）。12-20にユーザーの許可を得て取得した（[DATASETS.md](../DATASETS.md)）。
  - コーデックをこれらのシーンで評価する前に、私たちの描画と測りの道が、圧縮しない公式のモデルで、3DGSの論文の値を再現することを確かめる。ずれていれば、手法の差に評価の道の誤りが混ざる。
  - テーマ（辞書・共有の知識）の仮説を判定する実験ではない。最後の評価の準備である。

## 方法

- 入力：各シーンの`point_cloud/iteration_30000/point_cloud.ply`を、圧縮せずに使う。
- 道：[`gsclab.standard_scenes`](../../src/gsclab/standard_scenes.py)の`quality`。描画と測りは[`gsclab.fcgs_render`](../../src/gsclab/fcgs_render.py)で、DL3DVの評価と同じコードである。
- 決まり：3DGSの`render.py`と`metrics.py`が、公開のモデルに行うこと。
  - 画像のフォルダは、モデルの`cfg_args`の`images`を使う。`render.py`は`cfg_args`を読み込むためである。
    - 読んだ値：Mip-NeRF 360の屋外の5シーンはimages_4、屋内の4シーンはimages_2、Tanks and TemplesとDeep Blendingはimages。
    - 13シーンとも`resolution=1`（そのフォルダの大きさのまま）、`eval=True`、`sh_degree=3`、黒の背景。
    - どのフォルダも幅1,600画素未満なので、3DGSのresolution −1でも縮まない。
  - 名前順で8枚ごとがtestの視点。testの数は、16（stump）〜39（room）。シーンごとの数は[DATASETS.md](../DATASETS.md)の表にある。
  - 描画を8bitに丸めてから測る。
    - PSNR。
    - SSIM（3DGSの`ssim`）。
    - LPIPS（VGG、[0,1]の入力。3DGSの`metrics.py`とFCGSの検証の書き方と同じ）。
  - 各指標は、testの視点の平均である。
- CPUでの確かめ（[`tests/test_gsclab.py`](../../tests/test_gsclab.py)。どれも通った）：
  - `views`（画像のフォルダを選べるようにした）は、3DGSの読み込み（`--images`を付けた`readColmapCameras`）と、名前・分け方・姿勢・視野・画像の大きさで一致する。bicycleのimages_4、roomのimages_2、truck、drjohnsonで確かめた。
  - `cfg_args`は文字として読み、評価しない。
  - 判定（`verdict`）は、下の閾値を機械的に当てる。
- 比べる値：3DGSの論文の付録の表4〜9の、Ours-30Kのシーンごとの値（`REFERENCE`）。
  - arXivのHTML版から要約を通して読んだもので、逐語ではない。
  - 各データセットの平均は、逐語で読んだ表1（Mip-NeRF 360 27.21、Tanks and Temples 23.14、Deep Blending 29.41）と、印字の桁まで一致する（テスト）。
- GPU：1つのjob（`gsclab.launch`、W&B）。13シーンを順に回し、6 GBを取る。bicycle（6.13M個）で、配列の大きさから約4.2 GBの山と見積もった。
  - 設定：[`configs/fcgs/e090.yaml`](../../configs/fcgs/e090.yaml)。
  - キュー：[`scripts/train/queue_E090.sh`](../../scripts/train/queue_E090.sh)（e090）。

## 判定（H90a。PSNR、シーンごと。runの前に固定）

- 再現した：13シーンすべてで、|私たちのPSNR − 論文の値| ≤ 0.10 dB。
- 近い：すべて0.30 dB以内で、0.10 dBを超えるシーンがある。そのシーンごとに原因を調べて書いてから、この道を使う。
- 再現しない：0.30 dBを超えるシーンがある。原因を見つけて直し、この判定をもう1度行うまで、この道を最後の評価に使わない。
- 0.10 dBの根拠：
  - 同じモデルを同じ視点で描くなら、差はほぼ0になるはずである。
  - JPEGの復号（libjpegの版）や描画の実装の版の違いで、0.01〜0.05 dBずれうる。
  - 論文の値は小数3桁に丸めてある（±0.0005 dB）。
- SSIMとLPIPSは記述にとどめ（差を書く）、判定に使わない。LPIPSの実装（`lpips`のpackageと3DGSの`lpipsPyTorch`）が違いうるため。
- 判定は`python -m gsclab.standard_scenes verdict`が出す。キューは、jobの後に自動で回す。判定の後に基準を変えない。

## 第2段（記述。判定しない。第1段の後に、別に書いてから回す）

- FCGS（F0、公開のまま）の5つのλで13シーンを符号化し、実バイト（`len(scene.bin)`）とPSNRを並べる。FCGSの結果のファイル（highrateとlowrate）の点も、同じ図に置く。
- 入力は同じではない。FCGSの結果のファイルのGaussian数は、公式のモデルの0.946〜1.122倍で、どのシーンも一致しない（[DATASETS.md](../DATASETS.md)）。そのため、FCGSの値とは直接は比べず、形が似ているかだけを書く。
- そのうえで、テーマの最後の形（記憶の線の結果で決まる）を、同じ入力・同じ道で評価する。

## 実行

- GPUの順番：e089の後ろ。テーマの実験（E084〜E089）を先に回す。
- 見積もり：13シーンの読み込みと描画で、30分ほど。

## 経過（判定に使わない）
- 12-27 20:58 UTC：第2段（記述）のうち、テーマの最後の形の評価を、判定のある実験[E095](E095_fcgs_standard_scenes.md)として、別に登録した。F0（λ1e-4・4e-4・16e-4）のビットと、そのPSNRも、E095で測る。第1段と、その判定は変えない。
- 12-27 21:56 UTC：第1段を、GPUの順番を待たずに、空きに入る小さなジョブとして始めた（21:53、上限3.5 GB。[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r7hniivs)）。
  - 登録のときは、一番大きいシーンの山を約4.2 GBと見て、6 GBを取ることにしていた。描画の道を軽くしたので（全部の視点を描いてから、Gaussianをカードから下ろし、そのあとで測る）、3.5 GBに下げた。devの1シーンで、軽くする前と、PSNR・SSIM・LPIPSが全部の桁で同じだった（[E094](E094_fcgs_combined_rates.md)の画質の道と同じコード）。
  - シーンごとに結果を残し、読む前にメインメモリの空きを待つようにした。測るもの・決まり・判定は変えていない。

## 結論

## 結果
