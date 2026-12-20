# 2026-12-20（朝）：E085のSが終わり直前にpinned memoryで止まり、学びのコードを直して学び直した。標準のシーンの3DGSの公式のモデルを取得し、E090を事前登録した

- 書いた時刻：2026-12-20 06:20
- 前の記録：[2026-12-19_codec_v2_memory_arms.md](2026-12-19_codec_v2_memory_arms.md)

## E085のSのseed 0が39,400回目で止まった

- 12-20 04:30、[E085](../experiments/E085_fcgs_scene_memory.md)のSのseed 0（[nstfptx7](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nstfptx7)）が、4万回のうち39,400回目で止まった（27.6時間）。学びはcheckpointを最後に1回だけ書く作りなので、何も残らなかった。
- 原因：batchをpinned memoryに置くところで、CUDAが「out of memory」を返した。
  - GPUのメモリでもホストのメモリでもない。WSL2では、全プロセスのpinned memoryの合計に上限がある（Windowsが決め、値は公開されていない）。
  - このとき、E084のMCが7.3 GBのpinned memoryを持っていた（`/proc`の`RssShmem`）。ホストのメモリには、約12 GBの空きがあった（W&Bのsystemの記録）。
- 止まるまでの曲線（記述）：devの複数partのシーン5つのpart 1で、5,000回 6.32%から35,000回 7.93%まで。
- 直したこと（b159167）：pinned memoryを断られたら、空きblockを放してもう1度試し、また断られたら、そのbatchを普通のメモリで使う。値は同じで、写しが待つだけ。記憶の線の3つの学びのループ（E084・E088・E089、E085、E087）に入る。
- キューが自動で始めた2回目（前のコード）は止めた。同じ失敗でもう1度止まると、キューが止まり、GPUの枠も失うため。05:06に、直したコードで1回目から学び直した（[kirp2em3](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kirp2em3)）。
  - 1回目と2回目の最初の記録は、1回目とすべての値で同じだった。同じseedで、同じ行を同じ順に引くため。
  - 学びは12-21の朝に終わる見込み。E085の予定は約1日遅れる。

## 途中からの再開は書いたが、既定で切った

- 500回ごとに学びの状態を保存し、止まった学びを最後の保存から続ける仕組み（`fcgs_memory_train.Resume`）を書いた（b159167）。CPUのテストでは、止めて再開した学びが、続けた学びとパラメータまで一致した（データが回数で決まる小さな例）。
- しかし、計画の12-19の追記で、再開は、続けた場合と止めて再開した場合でビット単位の一致を確かめた新しいループだけに入れ、登録済みの実験には入れないと決めていた。
  - この再開は、再開の後の行を別のseedで引き直すので、その確かめを通らない。
  - E085のSは、同じseedのE084のMと同じ行を同じ順に引く対の作りで、再開するとそれが崩れる。
  - 時間より正確さを先にする方針にも合わせ、既定で切った（5230cc5）。E084〜E089は、止まれば登録どおり1回目から学び直す。
- 5つのノート（E084・E085・E087〜E089）と計画に、訂正を書いた。
- 残るリスク：再起動や、別の理由で長い学びが止まれば、登録どおり最初からになる。E084のMCの学び（前のコード、残り数時間）は、pinned memoryの逃げ道も持たない。

## 標準のシーンの3DGSの公式のモデル（ユーザーの許可を得て取得）

- `/datasets/3DGS-pretrained`。Inriaのサーバーのmodels.zip（14,660,630,999 B、SHA-256 `b922a42b…c5813d`）。
  - zipの中身が決まった117項目とちょうど一致することを確かめてから展開した。65ファイルのCRC-32もすべて確かめた。
  - 記録：[DATASETS.md](../DATASETS.md)、`configs/reference/3dgs_pretrained_models_manifest.json`。
- `cfg_args`（モデルを学んだ設定）：
  - Mip-NeRF 360の屋外はimages_4、屋内はimages_2、Tanks and TemplesとDeep Blendingはimages。
  - どれも`resolution=1`、`eval=True`。`model_path`は`./eval/<scene>`で、著者の評価のrunのものである。
- FCGSの結果のファイルのGaussian数は、公式のモデルの0.946〜1.122倍で、どのシーンも一致しない。
  - FCGSは、自分で学んだ3DGSを入力にした。FCGSのシーンごとの値は、直接は比べられない。
  - FCGSのhighrateのPSNRが、いくつかのシーンで3DGSの論文の値を超える（room・kitchen・train）ことも、これと合う。

## E090を事前登録した（最後の評価の準備）

- [E090](../experiments/E090_standard_scenes_protocol.md)：圧縮しない公式のモデルで、私たちの評価の道（`gsclab.standard_scenes`と`gsclab.fcgs_render`）が、3DGSの論文のシーンごとの値（Ours-30K）を再現するか。
  - 再現：13シーンすべてで0.10 dB以内。近い：すべて0.30 dB以内。それ以外は、再現しない。
- 比べる値は、論文の付録の表から要約を通して読んだもの。データセットごとの平均が、逐語で読んだ表1と印字の桁まで一致することを、テストで確かめた。
- `views`は、画像のフォルダを選べるようにした。4シーンで、3DGS自身の読み込みと名前・分け方・姿勢・視野・大きさが一致した。
- 6 GBの1つのjob。GPUの順番はe089の後ろで、テーマの実験を先に回す。

## 文献の確かめ（上から）

- 記憶の線に近い最近の仕事を探した（復号済みの近くの点への注意、記憶・検索の確率モデル、写しの仕組み）。
- 新しいものは見つからなかった。LocoMoco（2512.00877、FCGS比BD-rate約−10%、コード未公開）、LayeredCGS（ECCV 2026、FCGS比−35%）、kNN-LM、PoLoPCAC、DALD-PCACなどは、すでに文献の記録とE084・E085・E088のノートにある。
- 写すこと（M）とパラメトリックな文脈（N）の差は、E088が測る。LocoMocoのような注意の文脈との違いを書くとき、E088の結果が根拠になる。

## GPUの見通し

- 5つのキュー（E074の2つのlane、E077b、E084、E085）が21.5 GBの予約をすべて持っている。
- 手のprobe（codecp・e086p・e083p）とE086〜E090は、空きを待つ。

## 次

- 見張りの知らせごとに記録する。
  - E077のFDrpTの評価。
  - E074のseed 1。
  - E084のMCのseed 0（昼ごろ、devの評価が続く）。
  - E085のSのseed 0（12-21の朝）。
- E090の第2段（FCGSのF0を13シーンで）は、第1段の判定の後に書く。
