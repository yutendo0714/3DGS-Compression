# E041：シーンをまたいで学んだ確率モデルと辞書（送らない）— 各シーンは線形の変換（Orbit-L）で、その空間に特徴を写す（段階Cの第1版、開発用の3シーンでの予備実験）

- 作成：2026-11-23 01:00（目的・仮説・判定基準は結果を見る前に固定） / 状態：事前登録
- 位置付け：
  - 新テーマ（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7）の形2。DCAEの辞書は、全画像で共有して送らない。この実験は、3DGSでそれにあたる形を確かめる。
    - COSAの確率モデル（座標の文脈より後ろ）と辞書を、ほかのシーン（DL3DV）で一緒に学ぶ。
    - 開発用のシーンでは、それを固定して、送らずに使う。
  - ユーザーの問い（2026-11-22）「共通の空間に写す変換をどうするかが肝」への、この実験での答え：
    - 写す先の空間は、共有の確率モデルそのもので決める（共有の描画MLPで決める形3とは別の道。E038とは独立に回せる）。
    - 写す変換は、シーンごとの3つの部品で作る。
      - 特徴の線形の変換：Orbit-Lのz = M f（[E021](E021_orbit_gl.md)）。Mは描画MLPに畳み込めるので、送らない。
      - 座標の文脈の層：シーンごとに学んで送る。
      - 長さの単位を持つ層：シーンごとに学んで送る。
  - 得の見込み：COSAの確率モデル（fp16で39,008 B）のうち、37,120 Bを送らずに済む。シーンごとに送るのは、944個の重み（1,888 B）だけになる。
    - 開発用のシーンのO3のファイルに対して、λ0.008で3.4〜4.0%、λ0.002で1.2〜1.5%、λ0.0006で0.6〜0.8%にあたる。
    - 共有の確率モデルが、シーンごとに学んだものより合わない分は、属性のビットが増えて、この得から引かれる。
    - 送らないので、辞書を大きくしても費用は増えない（DCAEと同じ128項目にする）。
  - [E040](E040_warmstart_screen.md)の結論により、形は学習の全体で確かめる。読むときは、[E039](E039_o3_seed_reference.md)の差と並べる。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

### モデル（[`gsclab.models.cosa_shared_prior`](../../src/gsclab/models/cosa_shared_prior.py)、[`gsclab.models.shared_prior`](../../src/gsclab/models/shared_prior.py)）

- 土台は[E033](E033_dict_context.md)のモデル（`gsclab.models.cosa_orbit_dict`）。COSAの融合した文脈cに、辞書のcross-attentionの出力を足す。ゲージはOrbit-L（`model.orbit_linear=true`）にする。
  - Orbit-T（O3）のチャネル別ステップは、畳み込むときに特徴のheadを書き換える。共有のheadは書き換えられないので、使えない。
  - Orbit-LのMは、回転とチャネルの大きさと斜めの混ぜを含み、描画MLPの最初の層だけに畳み込まれる。E021のroomでは、OLとO3の差は小さかった（同じλでサイズ±0.9%、PSNR 0.06 dB以内）。
- 共有する部品（送らない）：
  - latentの確率モデル、latentの文脈の層、融合の層。
  - 位置のスケール・offset・Gaussのスケール・特徴の確率モデル。ただし、スケールの2つのheadの最後の層は除く。
  - 辞書のブロック（N = 128、d = 32、FFNの幅64）。
  - 重みは計28,121個で、そのうち辞書が9,561個。
- シーンごとの部品（学んで送る、944個、1,888 B）：
  - 座標の文脈の層：位置は、シーンをまたいで意味がない。
  - 長さの単位を持つ層：復号したlog位置スケールを読む層と、位置のスケール・Gaussのスケールのheadの最後の層。COSAは、これらの平均をシーンのvoxelの大きさから始める。
- 容器：`coded_model_parameters()`が共有の部品を除くので、確率モデルのバイトは、シーンごとの部品だけになる。
  - 復号器は、設定のファイルから同じ共有の部品を作り、指紋（sha256）で確かめる。
  - 圧縮のときに共有の部品が動いていないことも、指紋で確かめる。

### 共有の部品を学ぶ（[`gsclab.models.cosa_prior_pretrain`](../../src/gsclab/models/cosa_prior_pretrain.py)）

- シーン：DL3DVの6シーン。E035で共有の描画MLPを学んだ8シーンの、リストの先頭の6つを使う（074b6597・43975fac・6fbb0354・9689fea8・a9b62a77・bc292846）。
  - 解像度はそのまま（953 × 536）。8シーンの残りの2つは、anchorが多い（46万〜56万）ので使わない。
- 各シーンのλ：リストの順に0.0006・0.002・0.008を繰り返す。λごとに2シーンになる。共有の部品はλを入力に持たない。λへの合わせ込みは、シーンごとの部品と符号化のステップが担う。
- 出発点：各シーンの公式のScaffold-GS 15K（この実験で学ぶ。`model.physical_voxel_size=0.0`はE035と同じで、voxelの大きさはシーンから決める。画像はCPUに置く）。
- 学習：
  - 各シーンは、公式のfloatの符号化の段をそのまま回す（`config/codec30k_mipnerf360.yaml`、30,000回、maskの確定は25,000回、seed 0）。
  - シーンは1回ずつ順に回る。共有の部品は、各シーンの1回のあとに、そのシーンの勾配で1回進む。
    - 学習率は、その回の符号化の群の学習率（全シーンで同じ）。
    - 勾配は、COSAと同じく、シーンの符号化の部品と一緒に切り詰める。
    - 共有の部品は、計180,000回の更新を受ける。
  - 終わったら、共有の部品を保存する。各シーンを、共有の部品を送らない形で符号化・復号・評価する（記述）。

### 系と比べ方

| 系 | 中身 | run |
|---|---|---|
| O3 | Orbit-T（シーンごとの確率モデルを送る） | E023 |
| PD | 共有の確率モデル＋辞書（DL3DVで学び、固定、送らない）、Orbit-L、シーンごとの部品は送る。`--variant shared_prior`、`model.orbit_linear=true model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64 model.shared_prior=<上の共有の部品>` | **新規** |

- シーン：counter・kitchen・bonsai。λ = 0.0006、0.002、0.008。seed 0。新規は9 run。
- 公式のScaffold-GS 15Kから始める（E023と同じ）。設定は`config/codec30k_mipnerf360.yaml`。
- 結果を見る前に決めたこと（調整しない）：
  - DL3DVのシーンの選び方と数（6）、λの割り当て。
  - 辞書の大きさ（N = 128、d = 32、FFNの幅64）。
  - シーンごとに残す部品。
  - ゲージにOrbit-Lを使うこと。

### 実装の確認（テスト、[`tests/test_gsclab.py`](../../tests/test_gsclab.py)）

- 共有の部品のファイルがなければ、E033のモデルと1バイトも違わない。
- ファイルがあるとき：
  - 容器は、共有の部品の重みの数のちょうど2倍のバイトだけ小さい。
  - 確率モデルのバイトは、シーンごとの部品の重みの数の2倍。
  - 台帳は全体を覆う。
- 復号器について：
  - 指紋が一致する。
  - 特徴をOrbit-Lの座標で半ステップ以内に戻す。offsetも半ステップ以内に戻す。
  - 共有の部品は、畳み込みで変わらない。
- Scaffold-GS 15Kを読み込むとき：
  - COSAはheadを初期化し直す。そのあとも、共有の部品はファイルの値に戻る。
  - シーンごとの最後の層は、COSAの初期値になる。
- 設定のチェック：
  - Orbit-Tとの組み合わせは拒む。
  - 辞書の大きさが違うファイルも拒む。
- 学ぶ段について：
  - 2つのシーンのモデルが、同じ共有の重み（同じobject）を使う。
  - シーンのoptimizerには共有の重みが入らない。
  - 各シーンの勾配は、共有の部品と、そのシーン自身の部品にだけ届く。

### 試運転（判定に使わない、キューの最初）

1. DL3DVの2シーン（074b6597・43975fac）を、解像度1/4で、Scaffold-GSの段を600回回す。
2. その2シーンで、共有の部品を600回学ぶ（maskの確定を400回に早める）。各シーンの符号化・復号・評価が通ること、台帳と`decode_check`が通ることを確かめる。
3. その共有の部品で、counterのPDを、解像度1/4で600回学ぶ（maskの確定は400回）。台帳と`decode_check`が通ることを確かめる。

## 評価と判定基準（事前固定）

- E023・E033・E037と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。
  - 3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。
- **H41**：PD vs O3の3シーンの平均曲線で、PSNRのBD-rate ≤ −1%、かつSSIM・LPIPSのBD-rate ≤ 0。
  - 予備実験の基準で、H33・H37-Sと同じ強さ。最終の評価は、別に10シーンで行う。
- 9 runがそろった時点で判定する。外れ値は除外しない。

判定：

- **成立** →「シーンをまたいで学んだ確率モデルと辞書は、送らずに、シーンごとの線形の変換で使える。送らない分を含めて、O3より良い」と記録する。次に、次の3つを別のノートで設計する。
  - 分解：辞書なし、Orbit-Lなし（M = I）、共有の部品を初期値にしてシーンごとに学び直して送る形。
  - 広げる：DL3DVのシーンを増やす。共有の部品と辞書を大きくする（送らないので費用はない）。
  - 最終の評価（10シーン）。
- **不成立** → 記述の数字で、得と損を分けて記録する。
  - 送らずに済んだバイトを、streamごとのビットの増減と比べる。
  - λごとに見る。
  - 辞書の使われ方も見る。
  - 次の形は、損の出どころで選ぶ。形3（共有の描画MLP、E038）の道は、この結果と独立に続ける。
    - 属性のビットの損が大きいとき：シーンごとの小さな補正（共有の部品へのFiLMなど、送る）か、DL3DVのシーンを増やす。
    - λで偏るとき：λを入力に持つ共有の部品にする。

記述（判定に使わない）：

- シーンごとのBD-rate。同じλでのサイズとPSNRの差。
- streamごとのバイトの差（確率モデルの1,888 Bを含む）。latentのチャネルの潰れ方（E040の教訓）。
- 学んだMの大きさ（‖log M‖、条件数）。
- 辞書の注意の重みの使われ方（実効の項目数、上位の割合）。
- DL3DVの6シーンの結果（共有の部品を学んだシーンでのサイズとPSNR）と、学ぶ段の時間とGPUメモリ。
- 全runの`decode_check`。

## 実行

- tmux `e041`、`scripts/train/queue_E041.sh`：試運転 → DL3DVの6シーンのScaffold-GSの段 → 共有の部品を学ぶ段 → 開発用のシーンの9 run（λ0.002 → 0.008 → 0.0006）。
- 1本ずつ、ほかのキューの横で回す。`gsclab.gpuroom`で空きを確かめて予約し、`GSCLAB_GPU_FRACTION`で上限をかける。
  - 予約：Scaffold-GSの段は6 GB、学ぶ段は9 GB（落ちたら11 GBで1回やり直す）、開発用のrunはE033と同じ（7.8・9.0・9.6 GB）。
- ほかのキューとの順番は、`gsclab.gpuroom`の空きの順に任せる。

## 経過（判定に使わない）

- 2026-11-23 01:09、tmux `e041`で開始した。
- 01:22、試運転が通った。
  - DL3DVの2シーン（解像度1/4、Scaffold-GSの段600回、各約1分）で、共有の部品を600回学んだ（193秒）。
  - 2シーンとも、共有の部品を送らずに符号化・復号・評価できた。確率モデルのバイトは1,888 B。台帳は全体を覆い、`decode_check`も通った（全streamで半ステップ以内、maskは一致）。
  - その共有の部品で、counterのPD（解像度1/4、600回）も、同じく通った。
  - 共有の部品の数は28,121個（設計どおり）。
- 01:23〜05:34、DL3DVの6シーンの公式のScaffold-GS 15K（各約25分、画像はCPU）。anchorは105,028〜274,952。
- 05:38、共有の部品を学ぶ段を始めた（W&B [q2rjvl1m](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q2rjvl1m)）。GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）でE042の段階Aより先にした。
  - 500 iter（各シーン500回、合わせて3,000回）で737秒。このままなら約12時間。ピークのGPUメモリは4.91 GiB（予約は9.0 GB）。
- 2026-11-23 04:38の実験の方針（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §6）による追記：
  - この実験のH41（seed 0）は事前登録どおりに判定する。2 seedの読み直しは[E043](E043_two_seeds.md)（PDのseed 1）。
  - 6シーンの学習の結果だけで、外部の辞書の仮説を判断しない。学ぶシーンの数を増やした実験（各シーンを全λで学ぶ形も）を、別に事前登録する。

## 結果

（揃ってから）

<!-- results:start -->
### 集計（`python -m gsclab.analysis.shared_prior_runs` が自動生成。開発用の3シーン、seed 0。PD 0/9 run）

| シーン | λ | O3：PSNR / SSIM / LPIPS / MB | PD：PSNR / SSIM / LPIPS / MB | サイズ PD/O3 − 1 | ΔPSNR dB | streamの差（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | PDのM（‖G‖ / 条件数） | W&B（O3 · PD） |
|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 0.9154 / 0.1921 / 5.580 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5kk9r8fj) · — |
| counter | 0.002 | 29.412 / 0.9020 / 0.2186 / 3.110 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o57xvr06) · — |
| counter | 0.008 | 27.766 / 0.8505 / 0.2946 / 1.092 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ip1pamse) · — |
| kitchen | 0.0006 | 31.788 / 0.9283 / 0.1275 / 5.985 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ozq9zxgo) · — |
| kitchen | 0.002 | 31.180 / 0.9178 / 0.1483 / 2.955 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fekopod8) · — |
| kitchen | 0.008 | 29.370 / 0.8797 / 0.2207 / 0.978 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n55rsq8x) · — |
| bonsai | 0.0006 | 33.015 / 0.9468 / 0.1870 / 4.875 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rada4c2u) · — |
| bonsai | 0.002 | 32.349 / 0.9369 / 0.2059 / 2.509 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0b8578uc) · — |
| bonsai | 0.008 | 30.413 / 0.9014 / 0.2634 / 0.950 | — | — | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/de69qkl4) · — |

- 共有の部品を学ぶ段：まだ終わっていない

- H41：PDの9 runが揃ってから（事前規則）

<!-- results:end -->
