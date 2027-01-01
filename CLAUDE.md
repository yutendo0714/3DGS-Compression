# 作業規約（このリポジトリで作業する人・エージェント向け）

- 環境：`.venv/bin/python`（Python 3.10.22 / torch 2.9.1+cu128）。COSA-GSのモジュールはCWD=`third_party/COSA-GS`で動く（設定の`# include`がCWD相対）。`gsclab.launch`がこれを処理する。
- `third_party/COSA-GS`の追跡ファイルは変更しない（公式ベースラインの保全）。手法は`src/gsclab/`側でCOSAのクラスを継承して実装する。ビルド互換の修正だけは`patches/`に置き、submodule外でビルドする。
- 長時間ジョブは必ずtmux（`scripts/train/tmux_run.sh`）。GPUは1枚：既存キューの状態を`tmux ls`と`nvidia-smi`で確認してから投入する。
- 学習は必ず`gsclab.launch`/`gsclab.jobs`経由（W&B記録と`docs/experiments/runs.jsonl`への追記が自動で行われる）。
- 実験は開始前に`docs/experiments/E???_*.md`へ目的・仮説・判定基準を書き、完了後に結果表（W&Bリンク付き）と結論を追記する。判定基準を結果を見てから変えない。
- 研究の区切りごとに`docs/research_log/YYYY-MM-DD_<topic>.md`を書き、ドキュメント・台帳・コードをまとめてコミットする。
- レートは常に`len(scene.bin)`の実バイト（`gsclab.bitstream.ledger`で成分の合計が一致すること）。MB=1e6、MiB=2^20。
- **Claudeは常に動かしておかない（2027-01-01、利用者の指示。使用量を抑えるため）。** 実験はtmuxの自動運転（`scripts/ops/autopilot.py`、順番は`configs/autopilot.yaml`）が回し、Claudeは節目にだけ起きる。起きたとき（「再開」）と眠る前（「中断」）の手順、いまの状態、変えてはいけないものは、`docs/HANDOFF.md`にある。**セッションの最初に読む。**
  - 待つだけになったら、ターンを終える。背景に残す仕事は`scripts/ops/autopilot.py wait`の1つだけ。進み具合の見張り、途中経過のための起動はしない。
  - 起きたら、たまった判定をまとめて書き、次の実験を並べて、また眠る。登録前の下見は、次の登録に要るものだけにする。
