# 引き継ぎ：Claudeが起きたら、最初に読む

最終更新：2027-01-01 14:30 UTC。眠る前に「4. いま」を書き直す（ここの古い行は消してよい。記録は、実験ノートと研究ログに残る）。

## 1. 稼働のしかた（2027-01-01からの、利用者の指示）

- Claudeの使用量を抑えるため、**Claudeを常に動かしておかない**。待つだけになったら、ターンを終えて眠る。
- 実験は、tmuxの自動運転が回す：[scripts/ops/autopilot.py](../scripts/ops/autopilot.py)、順番は[configs/autopilot.yaml](../configs/autopilot.yaml)。前の実験が終わると次を始め、落ちた実験は15分後に続きから始める（3回まで）。
- Claudeが起きるのは、次の3つだけ。
  - Claudeなしでは、もう何も進まないとき（すぐ起きる）。
  - 終わった実験がたまったとき（眠ってから12時間より後に、まとめて1回）。
  - 利用者が話しかけたとき。
- 実験の様子は、Claudeなしで見られる：`logs/autopilot/STATUS.md`（1分ごとに新しくなる）、または `.venv/bin/python scripts/ops/autopilot.py status`。
- カードを空けたいとき：`.venv/bin/python scripts/ops/autopilot.py hold`（新しい実験を始めない。`go`で戻る）。動いている実験を止めるなら、先に[autopilot.yaml](../configs/autopilot.yaml)から外し、それからtmuxのセッションを閉じる（続きは、あとで同じ所から始まる）。
- 機械を再起動したあと：`scripts/train/tmux_run.sh autopilot .venv/bin/python scripts/ops/autopilot.py run` の1つで、全部が続きから始まる。

## 2. 起きたら（この順に）

1. `.venv/bin/python scripts/ops/autopilot.py status` を見る（待ち受けが起こしたときは、同じものが出ている）。セッションが新しければ、`tmux ls`でautopilotが生きているかも見る。
2. 終わった実験の判定を書く（5節）。たまった分を、まとめて片づける。
3. 失敗した実験があれば、`logs/<名前>.log`の終わりを読んで直し、`.venv/bin/python scripts/ops/autopilot.py again <名前>`で、やり直させる。
4. 次の実験を[autopilot.yaml](../configs/autopilot.yaml)に足す。カードの仕事が、少なくとも3日分並んでいるようにする。
5. 3節の手順で眠る。1回起きて使う手間は、これで終わりにする。登録前の下見は、次の登録にどうしても要るものだけにする。

## 3. 眠る前に

1. この文書の4節と、[EXPERIMENTS.md](EXPERIMENTS.md)、[RESEARCH_PLAN.md](RESEARCH_PLAN.md)を新しくし、コミットする。**pushは、利用者に頼まれたときだけ。**
2. このセッションの背景の仕事を全部止め、次の1つだけを、背景の仕事として始める：`.venv/bin/python scripts/ops/autopilot.py wait`。これが終わると、Claudeが起きる。いくつかのセッションで始めても、起こすのは、いちばん新しい1つだけである。
3. 短く報告して、ターンを終える。

利用者が「中断」と言ったら3節、「再開」と言ったら2節。**新しいセッションで「再開」と打つのが、いちばん安い**（長い会話を読み直さないため）。

## 4. いま（2027-01-01 14:30 UTC）

- 並べてある順：E095（標準の13シーン、実行中）、E103の2本の学習（実行中、19時ごろまで）、E104の下見、E096、E103の通し→E103の公式の絵、E102、E099の段1→段2、E100の確かめ→E100、E097。カードの1週間分より多い。
- 判定が済んだもの：E092、E093、E094、E098、E101（[EXPERIMENTS.md](EXPERIMENTS.md)）。要点は9節。
- このあと登録するかもしれないもの：E104（SPZの値も、同じ網と送る表で直す）。下見の結果が`logs/probes/e104_table_final.log`と`outputs/E104/_trial/exchange.json`に出る。形の案は10節。
- 最後に回すもの：E084の段2（近くの64行の代わりに、でたらめな64行。取っておくシーン heldout100d の取得が先に要る）。

## 5. 終わった実験の、判定の書き方

基準は、どれも登録ノートにある。**結果を見てから基準を変えない。** 表は、キューの終わりに集計が`<!-- results:start -->`と`<!-- results:end -->`の間へ書いている。「## 結論」に、判定・数字（± 2 SE）・予想との比べ・限界・W&Bのリンクを書く。見本は、[E093](experiments/E093_fcgs_learning_head.md)と[E094](experiments/E094_fcgs_combined_rates.md)の結論。

| 実験 | 集計（`.venv/bin/python -m gsclab.analysis.…`） | 気をつけること |
|---|---|---|
| E095 | `fcgs_standard_rates` | 判定は10シーン（counter、kitchen、bonsaiは除く）。H95-Cは、E094の平均との比。絵は、FCGSの公表値との照合も |
| E096 | `fcgs_thinned_rates` | 20シーン、λ4e-4、対照は`random0.5` |
| E103 | `fcgs_restored_colours` | 追補1で、BD-rateが定まらないときの読み方と、対照の読み方を改めてある。判定のあとに、追補1の(g)の記述（歩数と時間の図、復号に足す秒）を測る |
| E102 | `fcgs_carried` | 最初のシーンの主なバイトが、E093の`fresh`と等しいことを先に見る |
| E099 | `fcgs_without_fm` | aが0.5 ± 0.2に入ったら、V⁻を素の形でも1回学習してから読む |
| E100 | `spz_base` | 汎用の圧縮器は、シーンと種類ごとに、いちばん小さいものを相手にする |
| E097 | `family_kin` | 理想のビット。DとkのほかにEXPERIMENTSの線の言葉も、ノートのとおりに |

- 区切りごとに、研究ログ（`docs/research_log/`）・台帳・計画も新しくする。論文の下書き[shared_knowledge_draft.md](reports/shared_knowledge_draft.md)の、当てはまる節も直す。
- レートは実バイト。MB = 1e6、MiB = 2^20。λは小さいほどビットが多い。**確かめていないことを書かない**：数字・時刻・設定は、記録かコードから取る。コミット済みの文は消さず、日付のある行で直す。

## 6. 変えてはいけないもの

終わった評価と、これから続く評価が、モジュールの中身のハッシュを持っている。変えると、続きから始められないか、前のファイルと比べられなくなる。新しい動きは、新しいモジュールに書く。

- **頭とその評価（`src/gsclab/`）：** exact_resume、fcgs_block_reader、fcgs_bridge、fcgs_codec、fcgs_coded_sizes、fcgs_colours、fcgs_combined_codec、fcgs_combined_reader、fcgs_combined_train、fcgs_compact、fcgs_dict、fcgs_entropy、fcgs_error_memory、fcgs_error_train、fcgs_final、fcgs_fused、fcgs_fused_kernels、fcgs_fused_train、fcgs_geo、fcgs_head_learning、fcgs_late_head、fcgs_lean、fcgs_local、fcgs_memory、fcgs_memory_train、fcgs_near、fcgs_passes、fcgs_posterior、fcgs_refined_reader、fcgs_refined_train、fcgs_replay、fcgs_rows、fcgs_scene_errors、fcgs_scene_memory、fcgs_sites、fcgs_third_stage、fcgs_train、fcgs_window_memory、main_memory、paths、scene_store。
- **実ファイルの符号器（E093〜E096、E102が使う）：** fcgs_rapid.{h,cu,py}、fcgs_rapid_reader、fcgs_rapid_prior、fcgs_rapid_learning、fcgs_rapid_near.{cu,py}、fcgs_rate_files、fcgs_quick_codec、fcgs_lanes。
- **E103の最初の絵（check_E103.shを含む）が始まったら：** fcgs_restorer、fcgs_sent_layer、fcgs_layer_step、fcgs_way_back、table_coder、cuda_on_cpu。
- **始まったら変えない：** thinned_scenes（E096）、fcgs_carried（E102）、fcgs_without_fm（E099）、spz_base（E100）、family_tree・family_rows（E097）。
- **設定：** configs/fcgs/ の e092、e093、e094_scenes、e094_files、e094_quality、e095、e103（学習の部分）、始まった実験のもの。
- **消さない：** `~/.cache/gsclab/compiled`と`*.best_config`（カーネルの選び方。消すと、数字の最後の桁が変わりうる）。
- 実行中の`.sh`（待っているだけのものも）は編集しない。別の名前で作る。

## 7. 操作の決まり

くわしい理由は、Claudeの記憶（MEMORY.mdの各行）と、各スクリプトの頭にある。

- 長い仕事はtmux（`scripts/train/tmux_run.sh <名前> <スクリプト>`）。学習と評価は、必ず`gsclab.launch`経由。
- カードを使う手元の計測：`bash scripts/ops/guest.sh <客の名前> <カードのGB> <主メモリのGB> "<何の計測か>" <コマンド>`。客の名前は、e093_guest、e095_guest、e096_guest、e099_guest、e100_guest のうち、`ls logs/gpu_reservations`にないもの。同時に2つまで。
- テスト：`( setsid bash scripts/ops/run_tests_part.sh <名前> "<-kの式>" > /dev/null 2>&1 & )` → `logs/tests_<名前>.log`（最後が`rc=`）。初めの読み込みに数分かかる。走っている間、`src/`と`tests/`を変えない。
- 1つのコマンドは110秒まで。CPUだけの計測には`CUDA_VISIBLE_DEVICES=`と`ulimit -d 12000000`。
- **WSLの中で`nvidia-smi`を繰り返し呼ばない**（何千回も呼ぶと、数日で学習が3〜6倍遅くなる疑いがある）。カードの様子は`tail -1 logs/gpu_vidmm.jsonl`。
- カードの取り合いは[configs/gpu_order.txt](../configs/gpu_order.txt)の順。決まりの記録は`logs/gpu_reservations/_decisions.log`。
- 自分が始めたものだけを、PIDかtmuxの名前で止める。`pkill -f`は使わない。
- PyTorchのメモリは、ここでは切れぎれになりやすい（使っている量の倍近くを抱えることがある）。枠は、使う量 + 1.5〜3 GB。

## 8. しないこと、返事を待っていること

- いま進めるのは「共有の知識（辞書）」のテーマだけ。Orbit、ReCo、Setは終わった話。E068は止めたまま。
- **テーマの外の問い（12-27と12-29に聞いた。返事はまだ。もう聞かない）：** 絵への重みが大きいガウシアンに細かい値を、ほかに粗い値を送ること、記号の選び直し、向きの等価な表し方の選び直し。返事があるまで、実験しない。
- HFのトークンを書かない、読まない。`third_party/`の追跡ファイルと、`/workspace`のほかのプロジェクト（D-HAC++など）には触らない。外へ出すもの（検索の言葉も）に、利用者や、この研究の名前を入れない。
- paq8pxのビルドは、許可の仕組みに断られた。回り道をしない。Windows側のプログラムも、許可なしには動かさない。

## 9. 論文の線（いま言えること）

1. 外で学んだ辞書（固定でも、シーンごとに送っても）は、同じ大きさのMLPに勝てない（E069、E074、E077。0.05〜0.11%負ける）。
2. 効くのは、**そのシーンの、復号済みの行**を、共有の学んだ読み方で読むこと。公式の100シーンの実ファイルで、BD-rate −21.94 ± 0.35%（E094）。シーンの中で育つ読み方でも大部分は出せるが、ほかのシーンで学んだ読み方は、それより1.81 ± 0.16%小さい（E093）。
3. 値の側（E103）：復号のあとに、共有の網と、シーンが送る小さな表で値を直す。devでは、表のバイトも数えて、同じ画質のファイルが28〜41%小さい。うち、学んだ読み方の取り分は2〜4.5%。公式のtestは、これから。
4. 一般性：E095（種類の違うシーン）、E096（疎なシーン）、E100（学んだ符号器のないSPZ）、E099（土台の学んだ分布はまだ要るか）、E097（効くのは、近さか、複製の親戚か）、E102（読み方の知識は、何シーンで足りるか）。

近い研究と、調べた範囲は、[文献の調査](literature/2026-12-28_restoring_decoded_values.md)と、計画の各項。論文の前に、もう1度、先行研究を調べる。

## 10. 次の候補（登録していない）

- **E104（SPZの値を直す）：** E100と同じ10シーン、SPZの3つの設定（6/5、5/4、4/3）、腕は`near`（表あり・なし、2 seed）、`means`、`own`（2 seed）。比べる曲線は、SPZ自身の設定7/6〜3/2（`gsclab.spz_restorer`の`mode=curve`）。大きさは、SPZ v4の実バイト（`gsclab.spz_files`）+ 表。学習は、E103の学習と同じ形を2本（1本約5時間）、絵は150回で3〜4時間。うまくいけば、{確率、値} × {FCGS、SPZ}の表がそろう。
- **1つの頭で、3つのレートを読む：** 別のλで学んだ頭でも、得の81〜90%が残る（4倍の違い）。E099のあとに決める。
- 軽い頭（2チャネルずつ、AとGを外す）と、FCGSの変換ごと、記憶のまわりで学び直すことは、論文のあと。
