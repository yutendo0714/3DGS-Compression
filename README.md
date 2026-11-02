# 3DGS-Compression

3D Gaussian Splatting圧縮の研究・実験プロジェクト。公式 **COSA-GS**（arXiv 2609.30245）を基盤に、
提案3案（**Orbit-GS** / **ReCo-GS** / **SetCOSA**）の仮説を実bitstreamのR–Dで検証する。

- 研究計画と現在地：[docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)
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
