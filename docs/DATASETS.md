# データセット

`data/`はgitignoreされたsymlink集（`scripts/setup/02_link_datasets.sh`）。実体は`/datasets`（読み取り専用として扱う）。

| `data/` | 実体 | シーン | 形式 | COSA設定 |
|---|---|---|---|---|
| `mipnerf360` | `/datasets/mipnerf360` | bicycle, bonsai, counter, flowers, garden, kitchen, room, stump, treehill | COLMAP（`images/`, `sparse/0`）、原寸（例 bicycle 4946×3286、194枚） | `scaffold15k_mipnerf360`, `codec30k_mipnerf360` |
| `deep_blending` | `/datasets/hacpp_data/blending` | drjohnson, playroom | COLMAP | `*_deep_blending` |
| `tandt` | `/datasets/hacpp_data/tandt` | train, truck | COLMAP | `*_tandt` |
| `dl3dv` | `/datasets/DL3DV` | 223シーン（hash名、`images/`, `sparse/`, `undistorted/`） | `undistorted/`の生成手順は未検証（使う前に確認する） | 未使用（汎化評価の候補） |

その他（未使用・参考）：`/datasets/DL3DV-GS-960P`（公式3DGSモデル、FCGS分割manifest付き）、`/datasets/AnyPcc`（点群コーデック）、`/datasets/_dl3dv_staging`。

## 評価規約（COSA-GS公式に一致）

- 解像度：`resolution: -1`（長辺1600pxへ自動縮小、原寸`images/`から読む）。
- 分割：ファイル名順で8枚ごとにtest（Mip-NeRF 360 / T&T / Deep Blending）。
- 指標：描画を8bitに量子化してからPSNR/SSIM/LPIPS(VGG)。

## 追加取得の候補（必要になった時点で取得し、ここに記録する）

- BungeeNeRF（COSA論文の4つ目のデータセット、COSA設定あり）。
- MPEG GSCのテスト素材（標準化文脈での比較が必要になった場合）。

## 注意：ローダーの副作用

COSA-GS（3DGS系共通）の`readColmapSceneInfo`は、`sparse/0/points3D.ply`が無い場合に`points3D.bin`から生成して**データセット側に書き込む**（初期点群の色付きPLY）。内容は決定的な変換なので実験結果には影響しないが、`/datasets`が完全に読み取り専用ではない点に注意。
