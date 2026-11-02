# E000：Scaffold-GS 15K（全手法共通の初期値）

- 開始：2026-11-02 / 状態：実行中（tmux `baselines`）
- W&B：group `E000`（job_type `scaffold`）
- 出力：`outputs/scaffold15k/<dataset>/<scene>/point_cloud/iteration_15000/`

## 目的

COSA-GSと全提案手法のRD学習が共有する初期Scaffold-GS（15K iterations）を作る。同じ初期値を共有することで、手法間の差が初期化のばらつきに由来しないようにする（PROTOCOL §1「同じ初期Scaffold」）。

## 設定

- `python -m scaffold.train config/scaffold15k_<dataset>.yaml data.root=<data/...> data.scene=<scene>`（公式設定のまま、seed 0）。
- 対象：Mip-NeRF 360 ×9、Deep Blending ×2、T&T ×2。

## 結果

| dataset | scene | test PSNR | SSIM | LPIPS | anchors | 学習秒 | W&B |
|---|---|---|---|---|---|---|---|
| （E001キューの進行に合わせて追記） | | | | | | | |
