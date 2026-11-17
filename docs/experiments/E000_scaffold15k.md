# E000：Scaffold-GS 15K（全手法共通の初期値）

- 開始：2026-11-02 / 状態：完了（全13シーン。最後のtandt/truckは2026-11-16、tmux `chain`のPhase C）
- W&B：group `E000`（job_type `scaffold`）
- 出力：`outputs/scaffold15k/<dataset>/<scene>/point_cloud/iteration_15000/`

## 目的

COSA-GSと全提案手法のRD学習が共有する初期Scaffold-GS（15K iterations）を作る。同じ初期値を共有することで、手法間の差が初期化のばらつきに由来しないようにする（PROTOCOL §1「同じ初期Scaffold」）。

## 設定

- `python -m scaffold.train config/scaffold15k_<dataset>.yaml data.root=<data/...> data.scene=<scene>`（公式設定のまま、seed 0）。
- 対象：Mip-NeRF 360 ×9、Deep Blending ×2、T&T ×2。

## 結果

<!-- results:start -->
| dataset | scene | test PSNR | SSIM | LPIPS | anchors | 学習秒 | W&B |
|---|---|---|---|---|---|---|---|
| deep_blending | drjohnson | 29.319 | 0.9023 | 0.2676 | 263,202 | 880 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2456s583) |
| deep_blending | playroom | 31.044 | 0.9110 | 0.2625 | 222,434 | 454 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0f75y5j8) |
| mipnerf360 | bicycle | 24.711 | 0.7196 | 0.2977 | 993,097 | 1444 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lkorwarl) |
| mipnerf360 | bonsai | 31.712 | 0.9410 | 0.1925 | 529,534 | 639 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/392es1nf) |
| mipnerf360 | counter | 29.027 | 0.9104 | 0.1979 | 302,688 | 740 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ni6c6mz5) |
| mipnerf360 | flowers | 20.994 | 0.5582 | 0.3923 | 819,855 | 751 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vays6cbw) |
| mipnerf360 | garden | 26.873 | 0.8400 | 0.1462 | 861,280 | 1662 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sfob20qt) |
| mipnerf360 | kitchen | 30.899 | 0.9249 | 0.1296 | 347,723 | 864 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toqvsktl) |
| mipnerf360 | room | 31.404 | 0.9236 | 0.2031 | 318,846 | 1489 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/90os8aeu) |
| mipnerf360 | stump | 26.325 | 0.7460 | 0.2934 | 761,194 | 535 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m81aeqax) |
| mipnerf360 | treehill | 22.969 | 0.6374 | 0.3627 | 801,756 | 731 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n62k0h3y) |
| tandt | train | 21.632 | 0.8041 | 0.2318 | 238,517 | 979 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vxrgkttz) |
| tandt | truck | 25.623 | 0.8818 | 0.1524 | 401,320 | 501 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vt6xu4xr) |
<!-- results:end -->
