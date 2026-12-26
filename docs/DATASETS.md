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
  - 公式のtestの100シーンを、2026-12-26に同じ道具で取得した（E094の画質に使う）。34,399枚、zipの合計で29.2 GB。記録は`manifests/imgs_undist_official_test100.json`。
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

## 3DGSの公式の学習済みモデル（標準のシーン、2026-12-20〜）

最後の評価をDL3DV以外でも行うための、標準のシーンの入力の3DGS。FCGSもこれらのシーンで結果を出しているが、入力の3DGSは配っていない。ユーザーの許可（2026-12-20）を得て取得した。

- 実体：`/datasets/3DGS-pretrained`
  - `_archives/models.zip`：3DGSの公式の配布物。
    - URL：`https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip`
    - 大きさ：14,660,630,999 B（サーバーのContent-Lengthと一致。Last-Modified 2023-07-05 22:10:27 GMT）。
    - SHA-256：`b922a42bb4e938fe8e2ac5fbc2577724884335ada7deb3c4b86c5a4c92c5813d`（公式の値は公開されていない）。
    - 取得：`scripts/data/fetch_3dgs_pretrained.sh`。05:20〜05:57、約6.6 MB/s。
  - `models/<scene>/`：13シーン。どれも`cameras.json`、`cfg_args`、`input.ply`、`point_cloud/iteration_{7000,30000}/point_cloud.ply`を持つ。
    - 展開：`python -I scripts/data/extract_3dgs_pretrained.py`。zipの中身が、この決まった117項目（ファイル65、ディレクトリ52）とちょうど一致することを確かめてから展開した。
    - 65ファイルすべてのCRC-32を確かめた。展開後は16,755,936,764 B。
  - `manifests/models_zip.json`：各ファイルの大きさ・CRC-32・SHA-256、PLYのヘッダ、`cfg_args`の文字。写しを`configs/reference/3dgs_pretrained_models_manifest.json`に置いた。
- 画像と姿勢：上の表の`/datasets/mipnerf360`と`/datasets/hacpp_data/{tandt,blending}`（2026-11-02に公式の配布物と照合済み）。
- シーンごと（`gsclab.standard_scenes inventory`。`configs/reference/standard_scenes_inventory.json`）：

| シーン | データセット | 画像のフォルダ（`cfg_args`） | 30K Gaussian数 | FCGSの結果のファイルのGaussian数 | 比 | 視点 | test | 画像の大きさ |
|---|---|---|---:|---:|---:|---:|---:|---|
| bicycle | Mip-NeRF 360（屋外） | images_4 | 6,131,954 | 5,681,457 | 1.079 | 194 | 25 | 1237×822 |
| flowers | Mip-NeRF 360（屋外） | images_4 | 3,636,448 | 3,394,816 | 1.071 | 173 | 22 | 1256×828 |
| garden | Mip-NeRF 360（屋外） | images_4 | 5,834,784 | 5,623,998 | 1.037 | 185 | 24 | 1297×840 |
| stump | Mip-NeRF 360（屋外） | images_4 | 4,961,797 | 4,423,028 | 1.122 | 125 | 16 | 1245×825 |
| treehill | Mip-NeRF 360（屋外） | images_4 | 3,783,761 | 3,424,467 | 1.105 | 141 | 18 | 1267×832 |
| room | Mip-NeRF 360（屋内） | images_2 | 1,593,376 | 1,480,853 | 1.076 | 311 | 39 | 1557×1038 |
| counter | Mip-NeRF 360（屋内） | images_2 | 1,222,956 | 1,178,270 | 1.038 | 240 | 30 | 1558×1038 |
| kitchen | Mip-NeRF 360（屋内） | images_2 | 1,852,335 | 1,746,642 | 1.061 | 279 | 35 | 1558×1039 |
| bonsai | Mip-NeRF 360（屋内） | images_2 | 1,244,819 | 1,248,494 | 0.997 | 292 | 37 | 1559×1039 |
| truck | Tanks and Temples | images | 2,541,226 | 2,568,661 | 0.989 | 251 | 32 | 979×546 |
| train | Tanks and Temples | images | 1,026,508 | 1,084,643 | 0.946 | 301 | 38 | 980×545 |
| drjohnson | Deep Blending | images | 3,405,153 | 3,279,566 | 1.038 | 263 | 33 | 1332×876 |
| playroom | Deep Blending | images | 2,546,116 | 2,334,788 | 1.091 | 225 | 29 | 1264×832 |

- `cfg_args`は、どのシーンも`eval=True`、`resolution=1`（そのフォルダの大きさのまま）、`sh_degree=3`、黒の背景。`model_path`は`./eval/<scene>`で、3DGSの著者の評価のrunのものである。
- FCGSの結果のファイル（`third_party/FCGS/results/`）のGaussian数は、公式のモデルの0.946〜1.122倍で、どのシーンも一致しない。
  - FCGSは、自分で学んだ3DGSを入力にしたことになる。FCGSのシーンごとの値は、公式のモデルでの私たちの値と、直接は比べられない。
  - FCGSのhighrateのPSNRは、いくつかのシーンで3DGSの論文の値より高い（room 31.565対30.632、kitchen 31.479対30.317、train 21.916対21.097）。これも、入力の違いと合う。
- 評価の決まりと、論文の値の再現の確かめ：[E090](experiments/E090_standard_scenes_protocol.md)。
