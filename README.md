# 3DGS-Compression

3D Gaussian Splatting圧縮の研究・実験プロジェクト。大きさは、理論上のビット数ではなく、符号器が実際に書く大きさで比べる。

## いまの研究（2026-11-22〜）

- **テーマ**：学習した共有の知識（DCAE型の辞書など）を、3DGS圧縮の確率モデルでどう使うか。
- **土台**：FCGS（学習済みの3DGSを、シーンごとの学習なしで圧縮する方法）の公開の重み。変えるのは確率モデルだけで、復号されるGaussianはFCGSと同じである。だから、差が出るのはファイルの大きさだけになる。
- **ここまでの判定**（学びに使っていないシーンで、始める前に決めた基準による）：
  - 学習した外部の辞書は、同じ大きさのMLPを上回らなかった（[E069](docs/experiments/E069_fcgs_dictionary.md)、[E077](docs/experiments/E077_fcgs_part_token.md)）。
  - 効くのは、そのシーンの先に復号した行を記憶にして、共有の頭に読ませる形である。候補をシーンの前の部分まで広げると、さらに減る（[E085](docs/experiments/E085_fcgs_scene_memory.md)）。
- **測っている途中**：読む頭の全部入りと部品の効き目（[E092](docs/experiments/E092_fcgs_combined_head.md)）、復号しながら学び続ける頭（[E093](docs/experiments/E093_fcgs_learning_head.md)）、3つのレートの曲線（[E094](docs/experiments/E094_fcgs_combined_rates.md)）。これから、種類の違うシーン（標準の13シーン、[E095](docs/experiments/E095_fcgs_standard_scenes.md)）と、間引いて疎にしたシーン（[E096](docs/experiments/E096_fcgs_thinned_scenes.md)）。

2026-12-07までは、公式の**COSA-GS**（arXiv 2609.30245）を基盤に、3案（**Orbit-GS** / **ReCo-GS** / **SetCOSA**）を検証した。この3案は終えている。

## 文書

- 研究計画と現在地：[docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)
- **まとめの下書き（いまのテーマの問い・答え・手法・足りない確かめ）**：[docs/reports/shared_knowledge_draft.md](docs/reports/shared_knowledge_draft.md)
- 研究動向サーベイ：[docs/3dgs_compression_literature_review.md](docs/3dgs_compression_literature_review.md)
- 提案パッケージ（読み取り専用）：[docs/proposals/COSA_GS_Research_Proposals_2026-10-15/](docs/proposals/COSA_GS_Research_Proposals_2026-10-15/README.md)
- 実験の規約と一覧：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)、作業記録：[docs/research_log/](docs/research_log/)

## 構成

```
3DGS-Compression/
├── configs/            datasets.yaml（シーン・COSA設定・λ）、reference/（論文公表値）
├── docs/               研究計画、環境・データ、実験規約、experiments/（実験ノート＋runs.jsonl台帳）、
│                       research_log/（日付別）、proposals/（入力資料）
├── patches/cosa-gs/    COSA-GSのビルド互換パッチ（submodule外でのみ適用）
├── scripts/
│   ├── setup/          00 Python(pyenv+venv) / 01 CUDA拡張 / 02 データリンク
│   └── train/          tmux起動、実験キュー
├── src/gsclab/         研究用パッケージ：launch（W&B付き実行）、jobs（キュー）、bitstream（実バイト台帳）
├── tests/              gsclab の単体テスト
├── third_party/        COSA-GS（submodule、d81f98a固定・無改変）、cutlass（取得物、gitignore）
└── data/ outputs/ logs/ wandb/ build/   （gitignore：データリンク、成果物、ログ）
```

## セットアップ

```bash
git submodule update --init --recursive
bash scripts/setup/00_python_env.sh      # pyenv Python 3.10.22 + .venv + torch 2.9.1+cu128
bash scripts/setup/01_build_extensions.sh # rasterizer, simple-knn, rANS, CUTLASS int8カーネル（sm_120対応）
bash scripts/setup/02_link_datasets.sh    # data/ -> /datasets
source .venv/bin/activate
```

詳細と既知の問題：[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)、データ：[docs/DATASETS.md](docs/DATASETS.md)。

## 実行

```bash
# ベースライン一式（E000 Scaffold 15K → E001 COSA int、再開可能）
scripts/train/tmux_run.sh baselines scripts/train/queue_E000_E001_baselines.sh
tmux attach -t baselines        # Ctrl-b d で離脱

# 個別ジョブ
python -m gsclab.jobs cosa --variant int --dataset mipnerf360 --scenes bicycle --lambdas 0.002
```

全runはW&B project `3dgs-compression-cosa`と`docs/experiments/runs.jsonl`に記録される。

## ライセンス上の注意

COSA-GSはInria/MPIIのGaussian-Splatting License（非商用の研究・評価目的のみ）。本リポジトリの派生物も同条件で扱う。
