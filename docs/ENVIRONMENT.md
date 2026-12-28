# 環境

## マシン

| 項目 | 値 |
|---|---|
| GPU | NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU、24 GB、compute capability 12.0（sm_120）、電力上限125 W設定 |
| Driver / CUDA | 596.21 / driver CUDA 13.2、toolkit nvcc 12.8（`/usr/local/cuda`） |
| CPU / RAM | 24 cores / 62 GB |
| OS | Ubuntu 22.04.5（WSL2）、gcc 11.4 |
| Disk | `/workspace`・`/datasets`は同一ボリューム（約4.2 TB空き、2026-11-02） |

## Python：pyenv + venv

- COSA-GSの開発環境（Python 3.10 / PyTorch 2.9.1）に合わせ、**pyenvでPython 3.10.22**を導入（`~/.pyenv`、`.python-version`で固定）。
- プロジェクト直下の`.venv`（`~/.pyenv/versions/3.10.22/bin/python -m venv .venv`）。
- PyTorchは**2.9.1+cu128**。上流READMEはcu130だが、拡張ビルドに使うnvccが12.8のため（torchはnvccとのCUDAメジャー版不一致を拒否する）。cu128 wheelはsm_120のSASSを含む。
- 再現：`bash scripts/setup/00_python_env.sh`（冪等）。

シェルでpyenvを使う場合は`~/.bashrc`に以下を追加する（本セットアップでは自動追記していない）：

```bash
export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init - bash)"
```

日常の利用は `source .venv/bin/activate`（またはスクリプトから`.venv/bin/python`を直接呼ぶ）。

## COSA-GS と拡張モジュール

- `third_party/COSA-GS`：git submodule、commit **`d81f98a78218cd2d8b26d0c15aaa571bba07830d`** に固定。**追跡ファイルは一切変更しない**（ビルド成果物は上流`.gitignore`の`build/`に入る）。
- `diff-gaussian-rasterization`, `simple-knn`：`pip install --no-build-isolation`で`.venv`へ。
- rANS符号器・空間充填曲線：初回import時にJITビルド（`scaffold_codec/*/build/`）。
- 整数推論カーネル `int_nn_ops`（CUTLASS）：
  - CUTLASSは`third_party/cutlass`（gitignore）、最新安定版タグ **v4.8.1**（`2c85f497`、2026-10-20）。
    ※E001の最初のrun（playroom λ=0.004）だけは、v4.8.0直後のcommit `0b55a2f6`でビルドした`.so`をロード済みのまま走っている。どちらのビルドもint8 GEMMがCPUの厳密整数積と一致する（int32累積は厳密）ため、bitstreamと復号結果はビルドに依存しない。
  - **sm_120問題**：`gemm.cu`は実行時に`cutlass::arch::Sm120`タグでCUTLASS 2.x `DefaultGemm`をインスタンス化するが、2.x APIにSm120の特殊化が無くコンパイル不能（著者環境はAda sm_89）。
  - **対処**：[patches/cosa-gs/0001-int-nn-ops-sm120-uses-sm80-tensorop.patch](../patches/cosa-gs/0001-int-nn-ops-sm120-uses-sm80-tensorop.patch) で sm_120 を Sm80 tensor-op経路（`mma.sync` int8、int32累積）へ割り当てる。ソースを`build/int_nn_ops/`へ複製してパッチ・ビルドし、`.so`だけをsubmoduleの無視対象`build/`へ置く。int8 GEMMはint32で厳密に累積するため結果はプラットフォーム非依存。
  - 検証：6形状（tensor-op/SIMT両経路、222k行を含む）でCPUのint64行列積と完全一致。
- 再現：`bash scripts/setup/01_build_extensions.sh`（最後にsubmoduleがcleanであることを確認）。

## FCGS と拡張モジュール（2026-12-07、テーマの共有の座標を持つcodec）

- `third_party/FCGS`：git submodule、commit **`31e59a4`**（[FCGS](https://github.com/YihangChen-ee/FCGS)、ICLR 2025、Apache-2.0 ＋ 商用禁止）。追跡ファイルは変更しない。5つのλの重みは、リポジトリの`checkpoints/`にある。
- 要る拡張：`gridencoder`・`gridcreater`・`freqencoder`（torch-ngp系のCUDA拡張）と、CUDAの算術符号器`arithmetic`。`diff-gaussian-rasterization`・`simple-knn`は、COSAのビルドを使う。
  - PyTorch 2はC++17が要るので、`-std=c++14`を`-std=c++17`にする：[patches/fcgs/0001-extensions-cxx17-for-torch2.patch](../patches/fcgs/0001-extensions-cxx17-for-torch2.patch)。ソースを`build/fcgs/`へ複製してパッチし、そこから`.venv`へ入れる。
  - 手順：`bash scripts/setup/03_build_fcgs_extensions.sh`。
  - 12-07に、このビルドはClaude Codeの自動モードの判定で拒否された。12-08にユーザーが許可し、4つともビルドして`.venv`に入れた（import可、submoduleはclean）。
- G-PCC（`tmc3`、MPEGの参照ソフト、release-v23.0-rc2）：12-08にユーザーの許可でビルドした（`bash scripts/setup/04_build_gpcc.sh` → `build/tmc13/cmake-build/tmc3/tmc3`）。CMake 4では`-DCMAKE_POLICY_VERSION_MINIMUM=3.5`が要る（ソースは変えない）。`gsclab.fcgs_bridge --gpcc`で、FCGSの位置の経路がこれを使う。テーマの比べでは、位置はどの系でも同じなので、判定には使わない（総ファイルの記述に使う）。

## データ

`bash scripts/setup/02_link_datasets.sh` → `data/`（gitignore）に`/datasets`へのsymlink。詳細は[DATASETS.md](DATASETS.md)。

## 実験管理

- **W&B**：`~/.netrc`でログイン済み（entity `mayuyuto0714-waseda-university`、ホスト forge.coreweave.com）。project `3dgs-compression-cosa`。
  既存のproject `3dgs-compression`には他の作業のrunが2,205件あり混在を避けるため、本リポジトリ専用に新設した。誤った場所に記録したrunは`python -m gsclab.replay --output <run dir>`でディスク上の記録（launch.json, metrics.jsonl, results.json）から再記録できる（台帳の行は置き換え）。
- **tmux**：長時間ジョブは必ず`scripts/train/tmux_run.sh <session> <command>`で起動（`logs/<session>.log`に記録、終了後もpaneを保持）。
- 規約の詳細は[EXPERIMENTS.md](EXPERIMENTS.md)。

## 既知の注意点

- **W&Bの予約ファイル名**：`run.save()`で`config.yaml`を渡すとW&Bが自分の設定を書き込み、symlink経由で元ファイルを上書きする（スモークテストで発生）。ランナーはファイルをArtifactへ**コピー**して保存する。
- **int版のバイアスオーバーフロー**：`export_sequential`はbias/(s_in·s_w)をint32へ丸める。ゼロ初期化された出力ヘッドの重みが育っていないと（例：1000 iterの短縮スケジュール）per-channel重みスケールが1e-5〜4e-7になりassertで停止する。30K学習では起きない想定だが、常にmaskされるslotのヘッドで発生しうる。スモークテストはfloat版で行う。
- **GPUの電力の上限が、熱で周期的に落ちる**（2026-12-28 03:47 UTCに記録から分かった。[`power_limit_cycle.py`](../scripts/analysis/hand_probes/ops/power_limit_cycle.py)で、W&Bの記録から見られる）：
  - 温度が約78 ℃に達すると、上限が160 Wから55 Wに落ち、約62 ℃まで冷えると戻る。周期は1〜数分。クロックの中央値は、160 Wのとき2,542 MHz、55 Wのとき1,245 MHz。
  - 55 Wの時間の割合は、部屋の気温につれて動く。12-27の日本時間1〜8時は0〜2%、同じ日の11〜18時は32〜50%、12-28の11〜12時は38〜43%。平均のクロックは、いちばん速い夜の約2,590 MHzに対して、昼は約1,900〜2,100 MHzになる。
  - だから、昼に測った速さから出した見込みは、最大で25%ほど長い。時間を測る実験（[E098](experiments/E098_fcgs_times.md)）は、割合の低い時刻に行う。圧縮率の測りには影響しない。
- **ジョブを起動するプログラムは、GPUにもPyTorchにも触らない**（2026-12-28 05:07 UTCから）：`gsclab.launch`は、GPUの名前を聞くために、自分でPyTorchを読み込んでいた。起動役はジョブが終わるまで残るので、1本あたりメインメモリ0.25 GBと、GPU 0.1 GB（ドライバの分）を抱え続けていた（6本で約1.5 GBと0.6 GB）。いまは、版はPyTorchの`version.py`から読み、名前は、起動から1度だけ、別のプロセスに聞く。
