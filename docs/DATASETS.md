# データセット

`data/`はgitignoreされたsymlink集（`scripts/setup/02_link_datasets.sh`）。実体は`/datasets`（読み取り専用として扱う）。

| `data/` | 実体 | シーン | 形式 | COSA設定 |
|---|---|---|---|---|
| `mipnerf360` | `/datasets/mipnerf360` | bicycle, bonsai, counter, flowers, garden, kitchen, room, stump, treehill | COLMAP（`images/`, `sparse/0`）、原寸（例 bicycle 4946×3286、194枚） | `scaffold15k_mipnerf360`, `codec30k_mipnerf360` |
| `deep_blending` | `/datasets/hacpp_data/blending` | drjohnson, playroom | COLMAP | `*_deep_blending` |
| `tandt` | `/datasets/hacpp_data/tandt` | train, truck | COLMAP | `*_tandt` |
| `dl3dv` | `/datasets/DL3DV` | 223シーン（hash名、`images/`, `sparse/0`, `undistorted/`） | `images/`は歪み補正済み（`sparse/0`はPINHOLE、約960×540、1シーン300〜400枚。2026-11-22に6シーンで確認） | 未使用（シーンをまたいで学ぶ部品の学習用の候補、新テーマ） |

その他（未使用・参考）：`/datasets/AnyPcc`（点群コーデック）、`/datasets/_dl3dv_staging`。

## DL3DV-GS-960P（FCGSの線、2026-12-08〜）

- 実体：`/datasets/DL3DV-GS-960P`（Hugging Face `DL3DV/DL3DV-GS-960P`、gated。取得の記録は`manifests/`）。
- 3DGS：`3DGS/<subset>/<scene>/point_cloud/iteration_30000/point_cloud.ply`。
  - E069の500シーン（学び480・dev 20）。
  - 公式のtestの100シーン（`gsclab.dl3dv_gs`）。
  - E074の取っておく100シーン（`configs/fcgs/heldout100.json`）。
- 画像と姿勢：`imgs_undist/<subset>/<scene>/{images, sparse/0}`。
  - E069の500シーンを、2026-12-15に`gsclab.dl3dv_imgs`で取得した。171,705枚、143.4 GB。記録は`manifests/imgs_undist_e069.json`。
  - 3DGSが学んだ画像（978 × 544、PNG）である。`sparse/0`の`cameras.bin`は原寸（3912 × 2175）の内部パラメータを持つ。
  - `/datasets/DL3DV`の同じシーンの画像とは、姿勢（`images.bin`）は同じだが、高さが1画素違う（978 × 543）。
- testの視点：名前順で8枚ごと（FCGSの検証スクリプトと同じ。`gsclab.fcgs_render`）。

## 評価規約（COSA-GS公式に一致）

- 解像度：`resolution: -1`（長辺1600pxへ自動縮小、原寸`images/`から読む）。
- 分割：ファイル名順で8枚ごとにtest（Mip-NeRF 360 / T&T / Deep Blending）。
- 指標：描画を8bitに量子化してからPSNR/SSIM/LPIPS(VGG)。

## 追加取得の候補（必要になった時点で取得し、ここに記録する）

- BungeeNeRF（COSA論文の4つ目のデータセット、COSA設定あり）。
- MPEG GSCのテスト素材（標準化文脈での比較が必要になった場合）。

## 注意：ローダーの副作用

COSA-GS（3DGS系共通）の`readColmapSceneInfo`は、`sparse/0/points3D.ply`が無い場合に`points3D.bin`から生成して**データセット側に書き込む**（初期点群の色付きPLY）。内容は決定的な変換なので実験結果には影響しないが、`/datasets`が完全に読み取り専用ではない点に注意。

## 公式配布物との照合（2026-11-02）

`/datasets`の中身が公式配布物そのものであることを、ファイル単位で確認した（過去の作業による改変がないことの確認）。

| データ | 公式配布物 | 照合方法 | 結果 |
|---|---|---|---|
| Deep Blending, T&T | 3DGS公式 `tandt_db.zip`（repo-sam.inria.fr、682,628,995 B）を新規取得 | zip内CRC32＋サイズ vs `/datasets/hacpp_data` | 1,056/1,056ファイル一致 |
| Mip-NeRF 360（7シーン） | `360_v2.zip`（storage.googleapis.com/gresearch/refraw360） | ローカルzipのMD5＝公式`x-goog-hash`（`zvLvOurwwGLb5lEwvCSYcA==`）、zip内CRC32 vs 展開済みファイル | MD5一致、6,534/6,534ファイル一致 |
| Mip-NeRF 360（flowers, treehill） | `360_extra_scenes.zip` | 同上（MD5 `RPQ0/DI5HC0L6bzRXyK9ag==`） | MD5一致、1,264/1,264ファイル一致 |

公式配布物に無いファイルは、完了マーカー、アーカイブ本体、`sparse/0/points3D.ply`（drjohnson, playroom, train, truck, bicycle）だけだった。`points3D.ply`は初期点群として読み込まれるので、COSA-GS自身の変換（`read_points3D_binary`→`storePly`）で`points3D.bin`から作り直したものと頂点配列が完全一致することを確認した。

再現：`python -I scripts/data/verify_zip_against_tree.py <zip> <dir> [zip接頭辞=dir接頭辞 ...]`、`cd third_party/COSA-GS && python ../../scripts/data/verify_points3d_ply.py <scene dir> ...`
