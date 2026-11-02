# 2026-11-02：プロジェクト立ち上げ、COSA-GS int版のsm_120ビルド、ベースライン投入

## やったこと

1. **入力資料の精読**：研究動向サーベイ（2026-10-21版）と提案パッケージ（2026-10-15、全12文書）を読み、COSA-GS公式コード（commit `d81f98a`、約6.8k行）と突き合わせた。提案資料の記述のうち、研究判断に効く事実を[RESEARCH_PLAN.md §2](../RESEARCH_PLAN.md)に表で固定した。特に：
   - 特徴の量子化ステップは32ch共通のスカラー1個（per-channel Δは無い）。ただしチャネル拡縮をMLP第1層へfoldする対角ゲージで同じ自由度が0 byteで得られる。
   - 特徴の確率モデルはチャネル独立（回転の利得源は因子化ギャップのみ）。
   - Offsetはslot固定ヘッド（K=10）、maskは1024パターンの共有CDF。
2. **先行プロジェクトの確認**（`/workspace/D-HAC++`）：同じCOSA commitで事後self-gaugeがno-go（Playroom λ=0.004、特徴 −7.6〜−11.7%だがPSNR −0.04〜−0.21 dB、RD曲線上の移動に劣る）。Orbit-GSの事後版は既に棄却済みと扱い、同時RD学習版だけを検証対象に残す。COSA論文のper-scene公表値（Tables 11–13）を`configs/reference/`へ取り込んだ。
3. **環境**：pyenvを導入しPython 3.10.22をビルド、`.venv`にtorch 2.9.1+cu128。rasterizer/simple-knn/rANS/空間充填曲線をビルド。
4. **int版の問題と解決**：`int_nn_ops`がsm_120でコンパイル不能（CUTLASS 2.x `DefaultGemm`にSm120特殊化なし）。sm_120をSm80 tensor-op経路へ割り当てるパッチを作り、submodule外でビルド。int8 GEMMはCPU int64行列積と5形状で完全一致。→ 先行プロジェクトではint版が未検証だったので、これでCOSAの「ビット一致復号」側も評価可能になった。
5. **実験基盤**：`gsclab.launch`（子プロセス実行、metrics.jsonl→W&B、完了後に実バイトledger・per-viewテーブル・台帳追記）、`gsclab.jobs`（再開可能キュー）、tmuxランチャー。
6. **スモークテストで見つけた2件**：
   - W&Bの`run.save("config.yaml")`がW&B自身の`config.yaml`とsymlinkで衝突し、COSAの設定ファイルを上書きした → Artifactへコピーする方式に変更。
   - int版を1000 iterに短縮するとexport時にbiasがint32を超える（ゼロ初期化ヘッドの重みが未成長）。短縮スモークはfloat版で行い、int版は本番スケジュールで検証する。
7. **提案パッケージ同梱の検証**：SHA256マニフェスト全15ファイル一致、`tests/` 5件合格、`probes/sanity_probes.py all`実行（直交ゲージのfloat不変性誤差1e-14、Prototype損益分岐11回、旧slotヘッドの不正置換誤差1.40）。

## 投入したジョブ

tmux `baselines`：`scripts/train/queue_E000_E001_baselines.sh`（E000 Scaffold 15K → E001 COSA int、Pilotシーンの中間レートから）。1ジョブでGPU使用率83〜85%・電力上限125〜144 Wに張り付くため、並列化はせず逐次実行。

## 次にやること

- E001の最初のcheckpoint（playroom λ=0.004）でint版の5K毎評価・最終compress/decompressが通ることを確認。
- E002（Pilot 0診断）のコード：実bitstream ledger、確率モデルの予測ビットと実ビットの差、Orbit（条件付き残差TC、チャネル別描画感度、ゲージ方向のRD勾配、FP16 fold誤差）、ReCo（ブロック分割、oracle近傍の残差エントロピー削減−indexコスト）、Set（H(pattern)とH(K)、slot役割、log2(K!)上界）。
