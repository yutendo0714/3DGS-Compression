# E042：形3の次の形 — 共有の描画MLP（E035のS128、固定）に、シーンごとのFiLM（隠れ層のγ・β、送る）を足す

- 作成：2026-11-23 02:53（目的・仮説・判定基準は結果を見る前に固定） / 状態：段階A完了（2026-11-23 15:59、**G42a成立**）、段階Bの9 runを実行中（2/9、2026-12-11）
- 位置付け：
  - 新テーマ（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7）の形3（共通の特徴空間）の2つ目の形。
  - [E035](E035_shared_render.md)の関門G35aは、0.009 dB差で不成立だった（S128はA0より−0.109 dB、基準は−0.10 dB）。損はcounterに集まり（−0.29 dB）、bonsaiではA0を上回った（+0.084 dB）。SSIM・LPIPSは、A0と同じか良かった。
  - E035の事前の規則は、不成立のとき「シーンごとの小さな補正」を次の形とする（例として、共有MLPの最後の層だけをシーンごとに送る形と、FiLM）。最後の層は、S128で約1.4万個（fp16で28 KB）と、公式の描画MLP（14.3 KB）より大きい。そこで、いちばん安いFiLMを試す。
  - FiLM（Perez et al., 2018）：各MLPの隠れ層の前活性に、シーンごとのγを掛けてβを足す。
    - h = ReLU(γ ⊙ (W₁x + b₁) + β)。そのあとは、共有の2層目と出力の活性化。
    - 1層目W₁（特徴を読む層）は共有のままなので、特徴の空間は共通のまま。シーンごとに変わるのは、各隠れユニットの尺度とずれだけ。
    - 費用：S128で3 × 2 × 128 = 768個、fp16で1,536 B（公式の描画MLPの約1/9）。
  - 共有の学習はやり直さない。E035のS128をそのまま使い、FiLMは開発用の各シーンでだけ学ぶ。
  - 関門（段階A）と、そのあとの符号化の段（段階B、成立のときだけ）を、このノートで両方とも事前登録する。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

- FiLM：[`gsclab.models.film_render`](../../src/gsclab/models/film_render.py)。各描画MLP（opacity・共分散・色）を、共有のSequential（固定）とγ（1から）・β（0から）で包む。始めは、共有のMLPと出力が同じ。
- 段階A（関門）：[`gsclab.models.scaffold_film`](../../src/gsclab/models/scaffold_film.py)。
  - E035のA-S128と同じ設定に、`shared.film=true`を足す：公式のScaffold-GS 15K、S128を固定、`data.data_device=cpu`、seed 0。
  - γ・βは、そのMLPの公式の学習率の予定（MLPと同じ群）で学ぶ。共有の重みは勾配を受けない（保存のたびに指紋で確かめる）。
  - 系：

    | 系 | 描画MLP | run |
    |---|---|---|
    | A0 | 公式（シーン自身のMLPを学ぶ） | 既存の`outputs/scaffold15k` |
    | A-S128 | S128を固定 | E035 |
    | **A-S128F** | S128を固定＋シーンごとのFiLM | **新規**（3 run） |

- 段階B（G42aが成立したときだけ）：[`gsclab.models.cosa_shared_film`](../../src/gsclab/models/cosa_shared_film.py)。
  - 公式のfloatのCOSA。描画MLPは、S128（固定、送らない）＋シーンのFiLM（段階Aから引き継ぎ、符号化の段でも学び、fp16で送る）。
  - 段階AのA-S128Fのcheckpointから始める。台帳の`render_mlp`は1,536 B。
  - 系：O0（公式のfloat、E023）と**SBF**（新規）。λ = 0.0006、0.002、0.008。seed 0。新規は9 run。設定はO0と同じ（`config/codec30k_mipnerf360.yaml`）。
- 実装の確認（テスト、[`tests/test_gsclab.py`](../../tests/test_gsclab.py)）：
  - 段階A：FiLMは始めは共有のMLPと同じ出力。勾配はγ・βにだけ届き、共有の重みには届かない。公式のcheckpoint（traceしたMLP）が、γ・βと共有の重みを符号化の段のモデルへ運び、同じ出力になる。
  - 段階B：FiLMを切ると、公式のfloatと1バイトも違わない。入れると、送る描画MLPの数はFiLMだけ（台帳の`render_mlp`はFiLMの数の2倍）、確率モデルのバイトはFiLMなしと同じ。復号器はγ・βをfp16の値のまま戻し、特徴は半ステップ以内。
- 試運転（キューの最初、counter、解像度1/4）：段階Aを600 iter → そこから段階Bを600 iter（λ0.002、maskの確定を400 iterに早める）。学習 → 圧縮 → 復号 → 評価が通り、台帳と`decode_check`が通ることを確かめてから、本番に進む。

## 判定基準（事前固定）

- **G42a（段階A）**：A-S128Fの3シーンの平均PSNR（テスト視点、8 bitに丸めた描画、公式の評価）≥ A0 − 0.10 dB（= 30.446 dB）。3 runが揃った時点で判定する。外れ値は除外しない。
- **H42（段階B）**：SBF vs O0の3シーンの平均曲線で、PSNRのBD-rate ≤ +1%（E038のH38と同じ非劣性の幅）。9 runが揃った時点で判定する。外れ値は除外しない。

判定：

- G42a成立 → 段階Bの9 runを回す（キューが自動で進む）。
- G42a不成立 → 「シーンごとのFiLMを足しても、共有の描画MLPは、Scaffold-GSの段で0.1 dBより大きく画質を落とす」と記録する。形3は閉じない。次の形：FiLMを共有の学習の中でも学ぶ（DL3DVの各シーンにFiLMを持たせ、共有の部品を「補正される前提」で学ぶ）、学習に使うシーンを増やす。
- H42成立 → 「共有の描画MLPとシーンごとのFiLMで、特徴の空間をシーンをまたいで揃えても、レートと画質はほとんど落ちない」と記録する。段階C（共通の特徴空間の上で、共有の確率モデルと特徴の典型構造の辞書を、DL3DVで学んで送らない形）を、別のノートで設計する。
- H42不成立 → 記述の数字で、損の出どころ（画質か、特徴のビットか）を分けて記録する。形3は閉じない。

記述（判定に使わない）：

- 段階A：シーンごとのPSNR・SSIM・LPIPS、anchorの数、A-S128との差、FiLMが恒等からどれだけ動いたか（MLPごとのγ − 1とβのRMS）。
- 段階B：SSIM・LPIPSのBD-rate、シーンごとのBD-rate、同じλでのサイズとPSNRの差、streamごとのバイト（描画MLPの1,536 Bを含む）、O3（E023）との比較。

## 実行

- tmux `e042`、[`scripts/train/queue_E042.sh`](../../scripts/train/queue_E042.sh)：試運転 → 段階Aの3 run（各6.0 GB、E035のA runと同じ）→ 集計（[`gsclab.analysis.shared_render_film`](../../src/gsclab/analysis/shared_render_film.py)がG42aを判定）→ 成立なら段階Bの9 run（λ0.002、0.008、0.0006の順、O0の見積もり＋1 GB）。
- 1本ずつ、ほかのキューの横で回す（`gsclab.gpuroom`で空きを確かめて予約し、`GSCLAB_GPU_FRACTION`で上限をかける）。

## 経過（記述。判定は3 runが揃ってから）

- 03:11、試運転が通った（counter・解像度1/4。段階A 600 iter → 段階B 600 iter。台帳の描画MLPはちょうど1,536 B、`decode_check`は全streamで半ステップ以内・maskは一致。ピークのGPUメモリは段階A 1.24 GiB、段階B 1.60 GiB）。03:11:42に段階Aの本番を始めた。
- counter（04:26）：A-S128Fは28.921 dB（A0より−0.106 dB、FiLMなしのA-S128より+0.186 dB）。SSIM 0.9101（A0 0.9104）、LPIPS 0.1949（A0 0.1979）。anchorは262,303（A0より−13.3%、A-S128とほぼ同じ）。
  - FiLMは恒等から大きく動いた（γ − 1のRMS：opacity 0.55・共分散 0.36・色 0.66、βのRMS：0.24・0.63・0.70）。
- kitchen（05:38）：A-S128Fは30.800 dB（A0より−0.100 dB、A-S128より+0.021 dB）。SSIM 0.9264（A0 0.9249）、LPIPS 0.1260（A0 0.1296）。anchorは316,768（A0より−8.9%）。
  - FiLMは同じくらい動いた（γ − 1のRMS：0.45・0.45・0.58、βのRMS：0.23・0.57・0.63）が、PSNRの戻りは小さかった（counterでは+0.186 dB）。
- bonsaiは、GPUの順番（E033 → E041 → E042）で、E033のrunが終わってから回る。
- bonsai（15:06〜15:59）：A-S128Fは32.044 dB（A0より+0.332 dB、A-S128より+0.248 dB）。SSIM 0.9446（A0 0.9410）、LPIPS 0.1842（A0 0.1925）。anchorは409,173（A0より−22.7%、A-S128とほぼ同じ）。
  - FiLMの動きは、ほかの2シーンと同じくらい（γ − 1のRMS：opacity 0.53・共分散 0.34・色 0.62、βのRMS：0.23・0.59・0.65）。
- 15:59、3 runが揃い、集計がG42aを判定した：**成立**。A-S128Fの3シーンの平均PSNRは30.588 dB（A0 30.546 dB、基準 ≥ 30.446 dB、A0との差+0.042 dB）。
  - 3シーンの平均では、SSIM（0.9270、A0 0.9254）・LPIPS（0.1684、A0 0.1733）もA0より良い。anchorは平均で16.2%少ない（329,415個と393,315個）。
  - シーンごとのA0との差は、counter −0.106 dB、kitchen −0.100 dB、bonsai +0.332 dB。平均を基準より上にしたのはbonsaiで、ほかの2シーンは、それぞれ基準の境目（−0.10 dB）にある（記述）。
  - キューは、事前の分岐（04:38の方針の変更でも同じ）のとおり、段階Bの9 runに進んだ（GPUの順番待ち）。

- 2026-11-23 04:38（G42aの判定の前）、実験の方針を変えた（ユーザーの指示、[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §6）：段階Bは、G42aの結果に関係なく回す。G42aは記録として判定する。H42と判定の手順は変えない。
  - キューは、G42aが不成立なら段階Aの後で止まる台本のまま走っている（走っている台本は書き換えない）。止まったときは、段階Bだけを同じ設定で始める。
  - FiLMを共有の学習の中でも学ぶ形は、この実験の結果に関係なく、別の実験として確かめる。
- 2026-12-08 11:44、GPUの順番で、このキューを[E070](E070_aligned_transfer.md)と一緒に、E051の後（E046・E048の前）に移した。
  - 段階Bの最初の3本（λ0.002）は、E070（共有のセットで、確率モデルにとっての座標がそろうか）の前提である。
  - 段階Bの設計とH42は変えない。
- 2026-12-09 23:00、段階Bの最初のrun（SBF・counter・λ0.002・seed 0、7.8 GB）が、22:59:10に始まった（[tbvhzh8y](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tbvhzh8y)）。
  - E051のpart aのキューが22:57:08に終わり、空いた枠に入った。同じ時刻に、E051のpart bの2本目（9.0 GB）も始まった。
  - 段階Bの9 runは、λ0.002・0.008・0.0006の順に、各λでcounter・kitchen・bonsaiの順で回す。1本2〜4時間の見込み。
- 2026-12-10 02:04、段階Bの1本目（SBF・counter・λ0.002・seed 0、[tbvhzh8y](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tbvhzh8y)）が終わった。学習は3時間02分。
  - 結果（O0は同じシーン・λの`outputs/E023/mipnerf360/counter/float_lmb0.002_seed0`）：

    | | PSNR | SSIM | LPIPS | MB |
    |---|---|---|---|---|
    | SBF | 29.180 | 0.9078 | 0.2006 | 3.837 |
    | O0 | 29.459 | 0.9023 | 0.2180 | 3.200 |

    - PSNRは−0.279 dBで、サイズは+19.9%。
    - SSIMとLPIPSは、段階Aと同じくO0より良い。
  - 確認：
    - 台帳の合計は`len(scene.bin)`と一致する（3,836,625 B）。描画MLPの成分は1,536 B。
    - `decode_check`は、全streamで半ステップ以内。maskは一致する。
    - 符号化の尺度の急な落ち込みはない（`late_training.falls`）。
  - サイズの差（+636,715 B）の内訳：

    | 成分 | 差 |
    |---|---|
    | offset | +412.7 KB |
    | 特徴 | +97.0 KB |
    | offsetのmask | +57.5 KB |
    | latent | +47.6 KB |
    | 幾何 | +26.4 KB |
    | 位置のスケール | +7.2 KB |
    | 描画MLP | −12.8 KB |

  - offsetが増えた理由（記述）：
    - 25,000回の最後のmaskの確定で、SBFはO0より多く残した。

      | | 確定前のanchor | 残ったanchor | 残ったoffset |
      |---|---|---|---|
      | SBF | 262,303（段階Aから） | 152,695 | 477,866（枠の18.2%） |
      | O0 | 302,688 | 135,745 | 272,353（枠の9.0%） |

    - SBFは少ないanchorから始めたのに、anchorを12.5%多く残し、offsetは1.75倍残した。
    - 1つあたりのバイトは、SBFのほうが少ない。offsetは1つ2.16 B（O0は2.27 B）、特徴はanchor 1つ11.85 B（O0は12.61 B）。サイズの差は、残した数から来ている。
    - 読み方（未確認）：COSAのmaskは、全offsetを「使う」から始める。描画で不透明度が正のoffsetだけが、不透明度×maskを通して画質の勾配を受ける。共有のopacity MLP＋FiLMで、不透明度が正になるoffsetが増えたのかもしれない。
  - PSNRの差は、最初のテスト（5,000回）からほぼ一定だった。

    | 回 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
    |---|---|---|---|---|---|---|
    | SBF − O0（dB） | −0.280 | −0.284 | −0.324 | −0.264 | −0.215 | −0.279 |

    - 最後の5,000回の伸び（30,000 − 25,000）は、SBF +0.037 dB、O0 +0.101 dB。
    - 段階A（Scaffold-GS 15K、レートの項なし）では、counterの差は−0.106 dBだった。符号化の段では、サイズが大きいのに差が広がった。
  - H42の判定は、9 runが揃ってから（事前規則）。
  - 2本目（kitchen・λ0.002、9.0 GB）は、GPUの空き待ち。E051のpart bとE069の80,000回のキューが動いており、kitchenの9.0 GBは今の空き（8.5 GB）に入らない。
- 2026-12-10 04:32、2本目（kitchen・λ0.002、9.0 GB）は、E051のpart bのキュー（GMbの残り15本）が終わるまで入れない見込みになった。
  - gpuroomは、走っているキューの最大の取り分を、runの合間も、小さいrunのあいだも、そのキューの分として取っておく。part bの最大の取り分は、bonsaiの9.6 GBである。
  - そのため、part bが7.8 GBのrunを回していても、E069の4.0 GBと合わせて4.0 + 9.6 + 9.0 = 22.6 > 21.5 GBになる。
  - GPUの順番（E051の後）と決まりのとおりなので、変えない。E070も、このキューの後ろで待つ。
- 2026-12-11 20:20、2本目（kitchen・λ0.002、9.0 GB）は、E051のpart bが終わった後の01:55:35に始まった（[sytqw6fi](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sytqw6fi)）。
  - マシンが02:37ごろに止まり（20:11ごろに再起動）、このrunは12,086/30,000回で止まった。
  - キュー（tmux `e042`）を20:17:58に入れ直した。キューの決まり（途中で止まったrunは、ログを`logs/failed_runs/E042/kitchen_lmb0.002_201821.log`に残して最初から回す）のとおり、20:18:53に最初から始まった（[9ktyye3e](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9ktyye3e)）。設定は変えていない。
- 2026-12-11 22:51、段階Bの2本目（SBF・kitchen・λ0.002・seed 0、[9ktyye3e](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9ktyye3e)）が22:48に終わった。学習は2時間26分（E069のrunとGPUを分け合った）。
  - 結果（O0は`outputs/E023/mipnerf360/kitchen/float_lmb0.002_seed0`）：

    | | PSNR | SSIM | LPIPS | MB |
    |---|---|---|---|---|
    | SBF | 31.050 | 0.9208 | 0.1379 | 3.880 |
    | O0 | 31.166 | 0.9172 | 0.1493 | 3.034 |

    - PSNRは−0.116 dBで、サイズは+27.9%。
    - SSIMとLPIPSは、counterと同じく、O0より良い。
  - 確認：
    - 台帳の合計は`len(scene.bin)`と一致する（3,879,620 B）。描画MLPの成分は1,536 B。
    - `decode_check`は、全streamで半ステップ以内。maskは一致する。
    - 符号化の尺度の急な落ち込みはない（`late_training.falls`）。
    - W&Bのサーバーは、このrunの途中で503（データベースの切り替え）を返した。クライアントが送り直し、W&Bの記録は最後まで揃っている（状態finished、履歴68行、PSNR 31.050）。
  - サイズの差（+845,739 B）の内訳：

    | 成分 | 差 |
    |---|---|
    | offset | +523.8 KB |
    | 特徴 | +116.9 KB |
    | offsetのmask | +100.4 KB |
    | latent | +63.4 KB |
    | 幾何 | +31.2 KB |
    | Gaussのスケール | +18.2 KB |
    | 位置のスケール | +4.6 KB |
    | 描画MLP | −12.8 KB |

  - 25,000回のmaskの確定で残った数（記述）：

    | | 確定前のanchor | 残ったanchor | 残ったoffset |
    |---|---|---|---|
    | SBF | 316,768（段階Aから） | 191,438 | 588,925（枠の18.6%） |
    | O0 | 347,723 | 164,626 | 286,376（枠の8.2%） |

    - counterと同じ形：SBFは少ないanchorから始めたのに、anchorを16.3%多く残し、offsetは2.06倍残した（counterでは12.5%と1.75倍）。
    - 1つあたりのバイトは、SBFのほうが少ない。offsetは1つ1.92 B（O0は2.12 B）、特徴はanchor 1つ8.32 B（O0は8.96 B）。サイズの差は、残した数から来ている。
  - PSNRの差の推移：

    | 回 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
    |---|---|---|---|---|---|---|
    | SBF − O0（dB） | −0.183 | −0.107 | −0.158 | −0.047 | −0.011 | −0.116 |

    - 最後の5,000回の伸び（30,000 − 25,000）は、SBF +0.125 dB、O0 +0.229 dB。
    - 2シーンとも、maskの確定（25,000回）の後の伸びが、SBFのほうが小さい（counterでは+0.037 dBと+0.101 dB）。kitchenでは、確定の直前にはほぼ並んでいた（−0.011 dB）。
  - H42の判定は、9 runが揃ってから（事前規則）。
  - 3本目（bonsai・λ0.002、9.6 GB）は、GPUの空き待ち。E053のpart c（9.0〜9.6 GB、残りのAの段34本）とE069の2つのキュー（4.0 GBずつ）が動いているあいだは、9.6 GBが入らない（4.0 + 4.0 + 9.6 + 9.6 > 21.5 GB）。GPUの順番どおりなので、変えない。
- 2026-12-12 09:30、段階Bの3本目（SBF・bonsai・λ0.002・seed 0、9.6 GB）が、E053のpart cが終わった後の09:26:43に始まった（[3jhlqzo2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3jhlqzo2)）。E069の2つのキュー（4.0 GBずつ）と並んで回っている。
- 2026-12-12 13:23、段階Bの3本目（SBF・bonsai・λ0.002・seed 0、[3jhlqzo2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3jhlqzo2)）が13:20に終わった。学習は3時間47分（E069の2つのrunとGPUを分け合った）。
  - 結果（O0は`outputs/E023/mipnerf360/bonsai/float_lmb0.002_seed0`）：

    | | PSNR | SSIM | LPIPS | MB |
    |---|---|---|---|---|
    | SBF | 32.414 | 0.9424 | 0.1924 | 3.263 |
    | O0 | 32.343 | 0.9363 | 0.2072 | 2.582 |

    - PSNRは+0.071 dBで、サイズは+26.4%。3シーンで初めて、同じλでPSNRがO0を上回った。ただし、サイズは大きい。
    - SSIMとLPIPSは、ほかの2シーンと同じく、O0より良い。
    - 段階A（Scaffold-GS 15K）では、bonsaiだけA-S128FがA0を大きく上回っていた（+0.332 dB）。
  - 確認：
    - 台帳の合計は`len(scene.bin)`と一致する（3,263,220 B）。描画MLPの成分は1,536 B。
    - `decode_check`は、全streamで半ステップ以内。maskは一致する。
    - 符号化の尺度の急な落ち込みが1回あった（14,500回、latentの尺度、logで−0.167）。2,500回以内に戻った（`late_training.falls`）。
    - W&Bの記録は最後まで揃っている（状態finished、履歴68行）。
  - サイズの差（+681,365 B）の内訳：

    | 成分 | 差 |
    |---|---|
    | offset | +457.5 KB |
    | 特徴 | +93.3 KB |
    | offsetのmask | +79.4 KB |
    | latent | +57.8 KB |
    | 幾何 | +22.1 KB |
    | Gaussのスケール | −16.1 KB |
    | 描画MLP | −12.8 KB |
    | 位置のスケール | +0.1 KB |

  - 25,000回のmaskの確定で残った数（記述）：

    | | 確定前のanchor | 残ったanchor | 残ったoffset |
    |---|---|---|---|
    | SBF | 409,173（段階Aから） | 165,729 | 481,395（枠の11.8%） |
    | O0 | 529,534 | 154,507 | 241,569（枠の4.6%） |

    - ほかの2シーンと同じ形：SBFは、anchorを7.3%多く残し、offsetは1.99倍残した（counterでは12.5%と1.75倍、kitchenでは16.3%と2.06倍）。
    - 1つあたりのバイトは、offsetでSBFのほうが少ない（2.02 B、O0は2.13 B）。特徴はanchor 1つ7.29 B（O0は7.22 B）。サイズの差は、残した数から来ている。
  - PSNRの差の推移：

    | 回 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
    |---|---|---|---|---|---|---|
    | SBF − O0（dB） | +0.083 | +0.105 | +0.114 | +0.098 | +0.029 | +0.071 |

    - 最後の5,000回の伸び（30,000 − 25,000）は、SBF +0.329 dB、O0 +0.287 dB。maskの確定の後の伸びがSBFのほうが大きいのは、3シーンでbonsaiだけである。
  - H42の判定は、9 runが揃ってから（事前規則）。
  - 4本目（SBF・counter・λ0.008・seed 0、7.8 GB）が、13:22:31に始まった（[wsr2dfe9](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wsr2dfe9)）。
- 2026-12-12 16:32、段階Bの4本目（SBF・counter・λ0.008・seed 0、[wsr2dfe9](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wsr2dfe9)）が16:31に終わった。学習は3時間3分（E069の2つのrunとGPUを分け合った）。
  - 結果（O0は`outputs/E023/mipnerf360/counter/float_lmb0.008_seed0`）：

    | | PSNR | SSIM | LPIPS | MB |
    |---|---|---|---|---|
    | SBF | 28.368 | 0.8788 | 0.2523 | 1.535 |
    | O0 | 28.254 | 0.8608 | 0.2861 | 1.149 |

    - PSNRは+0.114 dBで、サイズは+33.6%。bonsai・λ0.002に続いて、同じλでPSNRがO0を上回った。サイズの増え方（+33.6%）は、4本でいちばん大きい。
    - SSIMとLPIPSは、ほかの3本と同じく、O0より良い。
  - 確認：
    - 台帳の合計は`len(scene.bin)`と一致する（1,535,497 B）。描画MLPの成分は1,536 B。
    - `decode_check`は、全streamで半ステップ以内。maskは一致する。
    - 符号化の尺度の急な落ち込みはない（`late_training.falls`）。
    - W&Bの記録は最後まで揃っている（状態finished、履歴68行、metrics.jsonlは67行）。
  - サイズの差（+386,452 B）の内訳：

    | 成分 | 差 |
    |---|---|
    | 特徴 | +154.6 KB |
    | offset | +148.1 KB |
    | 幾何 | +34.2 KB |
    | offsetのmask | +31.5 KB |
    | Gaussのスケール | +17.8 KB |
    | 位置のスケール | +9.5 KB |
    | latent | +3.7 KB |
    | 描画MLP | −12.8 KB |

    - λ0.002の3本ではoffsetがいちばん大きかったが、この本では特徴がいちばん大きい。
  - 25,000回のmaskの確定で残った数（記述）：

    | | 確定前のanchor | 残ったanchor | 残ったoffset |
    |---|---|---|---|
    | SBF | 262,303（段階Aから） | 83,285 | 190,786（枠の7.3%） |
    | O0 | 302,688 | 63,950 | 106,397（枠の3.5%） |

    - 同じ形：SBFは少ないanchorから始めたのに、anchorを30.2%多く残し、offsetは1.79倍残した（同じcounterのλ0.002では12.5%と1.75倍）。anchorの多さは、λ0.002の3本（7.3〜16.3%）より大きい。
    - 1つあたりのバイトは、offsetでSBFのほうが少ない（1.87 B、O0は1.96 B）。特徴はanchor 1つ7.41 B（O0は7.23 B）。特徴の差（+154.6 KB）は、ほぼ残したanchorの数から来ている。
  - PSNRの差の推移：

    | 回 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
    |---|---|---|---|---|---|---|
    | SBF − O0（dB） | −0.292 | −0.213 | −0.124 | +0.001 | +0.116 | +0.114 |

    - 最後の5,000回の伸び（30,000 − 25,000）は、SBF +0.134 dB、O0 +0.136 dB で、ほぼ同じ（同じcounterのλ0.002では+0.037 dBと+0.101 dB）。差は、maskの確定までに開いた。
  - H42の判定は、9 runが揃ってから（事前規則）。
  - 5本目（SBF・kitchen・λ0.008・seed 0、9.0 GB）が、16:31:23に始まった（[8yeveour](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8yeveour)）。
- 2026-12-12 20:01、段階Bの5本目（SBF・kitchen・λ0.008・seed 0、[8yeveour](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8yeveour)）が19:58に終わった。学習は3時間14分（E069の2つのrunとGPUを分け合った）。
  - 結果（O0は`outputs/E023/mipnerf360/kitchen/float_lmb0.008_seed0`）：

    | | PSNR | SSIM | LPIPS | MB |
    |---|---|---|---|---|
    | SBF | 29.635 | 0.8921 | 0.1906 | 1.363 |
    | O0 | 29.408 | 0.8795 | 0.2218 | 0.990 |

    - PSNRは+0.226 dBで、サイズは+37.6%。λ0.008の2本とも、同じλでPSNRがO0を上回った。サイズの増え方は、5本でいちばん大きい。
    - SSIMとLPIPSは、ほかの4本と同じく、O0より良い。
  - 確認：
    - 台帳の合計は`len(scene.bin)`と一致する（1,362,523 B）。描画MLPの成分は1,536 B。
    - `decode_check`は、全streamで半ステップ以内。maskは一致する。
    - SBFには、符号化の尺度の急な落ち込みはない（`late_training.falls`）。O0には1回あった（29,000回、Gaussのスケールの尺度、logで−0.174。戻った）。
    - W&Bの記録は最後まで揃っている（状態finished、履歴68行、metrics.jsonlは67行）。
  - サイズの差（+372,277 B）の内訳：

    | 成分 | 差 |
    |---|---|
    | offset | +146.0 KB |
    | latent | +76.9 KB |
    | offsetのmask | +47.9 KB |
    | 幾何 | +45.3 KB |
    | Gaussのスケール | +35.7 KB |
    | 特徴 | +25.0 KB |
    | 位置のスケール | +8.2 KB |
    | 描画MLP | −12.8 KB |

  - 25,000回のmaskの確定で残った数（記述）：

    | | 確定前のanchor | 残ったanchor | 残ったoffset |
    |---|---|---|---|
    | SBF | 316,768（段階Aから） | 106,191 | 202,580（枠の6.4%） |
    | O0 | 347,723 | 73,834 | 99,611（枠の2.9%） |

    - 同じ形：SBFは、anchorを43.8%多く残し、offsetは2.03倍残した（同じkitchenのλ0.002では16.3%と2.06倍）。anchorの多さは5本でいちばん大きく、λ0.008の2本（30.2%、43.8%）はλ0.002の3本（7.3〜16.3%）より大きい。
    - 1つあたりのバイトは、SBFのほうが少ない。offsetは1つ1.67 B（O0は1.93 B）、特徴はanchor 1つ3.50 B（O0は4.69 B）。特徴の差が+25.0 KBにとどまったのは、1つあたりが少ないからである（counterのλ0.008では、1つあたりがほぼ同じで+154.6 KBだった）。
  - PSNRの差の推移：

    | 回 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
    |---|---|---|---|---|---|---|
    | SBF − O0（dB） | −0.280 | −0.089 | −0.019 | +0.175 | +0.232 | +0.226 |

    - 最後の5,000回の伸び（30,000 − 25,000）は、SBF +0.211 dB、O0 +0.217 dB で、ほぼ同じ。counterのλ0.008と同じく、差はmaskの確定までに開いた。
  - H42の判定は、9 runが揃ってから（事前規則）。
  - 6本目（SBF・bonsai・λ0.008・seed 0、9.6 GB）が、19:59:41に始まった（[zdx3sobs](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zdx3sobs)）。
- 2026-12-12 23:22、段階Bの6本目（SBF・bonsai・λ0.008・seed 0、[zdx3sobs](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zdx3sobs)）が23:19に終わった。学習は3時間16分（E069の2つのrunとGPUを分け合った）。
  - 結果（O0は`outputs/E023/mipnerf360/bonsai/float_lmb0.008_seed0`）：

    | | PSNR | SSIM | LPIPS | MB |
    |---|---|---|---|---|
    | SBF | 30.901 | 0.9187 | 0.2333 | 1.343 |
    | O0 | 30.434 | 0.9014 | 0.2647 | 0.972 |

    - PSNRは+0.467 dBで、サイズは+38.2%。PSNRの差もサイズの増え方も、6本でいちばん大きい。λ0.008の3本とも、同じλでPSNRがO0を上回った。
    - SSIMとLPIPSは、ほかの5本と同じく、O0より良い。
  - 確認：
    - 台帳の合計は`len(scene.bin)`と一致する（1,343,325 B）。描画MLPの成分は1,536 B。
    - `decode_check`は、全streamで半ステップ以内。maskは一致する。
    - 符号化の尺度の急な落ち込みは、SBFにもO0にもない（`late_training.falls`）。
    - W&Bの記録は最後まで揃っている（状態finished、履歴68行、metrics.jsonlは67行）。
  - サイズの差（+371,452 B）の内訳：

    | 成分 | 差 |
    |---|---|
    | offset | +147.6 KB |
    | 特徴 | +119.8 KB |
    | offsetのmask | +43.7 KB |
    | 幾何 | +39.6 KB |
    | latent | +18.8 KB |
    | 位置のスケール | +7.9 KB |
    | Gaussのスケール | +6.9 KB |
    | 描画MLP | −12.8 KB |

  - 25,000回のmaskの確定で残った数（記述）：

    | | 確定前のanchor | 残ったanchor | 残ったoffset |
    |---|---|---|---|
    | SBF | 409,173（段階Aから） | 92,348 | 202,446（枠の4.9%） |
    | O0 | 529,534 | 73,012 | 101,492（枠の1.9%） |

    - 同じ形：SBFは、anchorを26.5%多く残し、offsetは1.99倍残した（同じbonsaiのλ0.002では7.3%と1.99倍）。λ0.008の3本のanchorの多さ（26.5〜43.8%）は、どれもλ0.002の3本（7.3〜16.3%）より大きい。offsetは、6本とも1.75〜2.06倍。
    - 1つあたりのバイトは、offsetでSBFのほうが少ない（1.65 B、O0は1.84 B）。特徴はanchor 1つ4.24 B（O0は3.72 B）。
  - PSNRの差の推移：

    | 回 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
    |---|---|---|---|---|---|---|
    | SBF − O0（dB） | −0.094 | −0.031 | +0.213 | +0.303 | +0.498 | +0.467 |

    - 最後の5,000回の伸び（30,000 − 25,000）は、SBF +0.277 dB、O0 +0.308 dB。λ0.008の3本とも、差はmaskの確定までに開いた。確定の後の伸びのSBF − O0は、−0.031〜−0.002 dBだった。
  - H42の判定は、9 runが揃ってから（事前規則）。
  - 7本目（SBF・counter・λ0.0006・seed 0、7.8 GB）が、23:21:09に始まった（[j5vj5lhj](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j5vj5lhj)）。E070とE071は、まだ空き待ち（E069の2本と合わせて15.8 GBで、6 GBが入らない）。
- 2026-12-13 02:25、段階Bの7本目（SBF・counter・λ0.0006・seed 0、[j5vj5lhj](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j5vj5lhj)）が02:21に終わった。学習は2時間58分（E069の2つのrunとGPUを分け合った）。
  - 結果（O0は`outputs/E023/mipnerf360/counter/float_lmb0.0006_seed0`）：

    | | PSNR | SSIM | LPIPS | MB |
    |---|---|---|---|---|
    | SBF | 29.469 | 0.9149 | 0.1877 | 6.471 |
    | O0 | 29.777 | 0.9149 | 0.1932 | 5.743 |

    - PSNRは−0.308 dBで、サイズは+12.7%。PSNRは7本でいちばん大きく下回り、サイズも大きい。
    - SSIMは同じで、LPIPSはSBFのほうが良い。ほかの6本と違い、SSIMはO0を上回らなかった。
  - 確認：
    - 台帳の合計は`len(scene.bin)`と一致する（6,471,443 B）。描画MLPの成分は1,536 B。
    - `decode_check`は通った。位置のスケールの最大の誤差は0.500906ステップ、Gaussのスケールは0.500204ステップで、半ステップをわずかに越えた。どちらも、浮動小数の誤差として事前に置いた許容（0.5 + 0.001）の内である。特徴とoffsetは半ステップ以内で、maskは一致する。
    - 符号化の尺度の急な落ち込みは、SBFにもO0にもない（`late_training.falls`）。
    - W&Bの記録は最後まで揃っている（状態finished、履歴68行、metrics.jsonlは67行）。
  - サイズの差（+728,430 B）の内訳：

    | 成分 | 差 |
    |---|---|
    | offset | +736.1 KB |
    | offsetのmask | +57.0 KB |
    | Gaussのスケール | +14.7 KB |
    | latent | +8.6 KB |
    | 幾何 | −3.2 KB |
    | 位置のスケール | −8.5 KB |
    | 描画MLP | −12.8 KB |
    | 特徴 | −63.5 KB |

    - offsetの差だけで、サイズの差の全体を越える。
  - 25,000回のmaskの確定で残った数（記述）：

    | | 確定前のanchor | 残ったanchor | 残ったoffset |
    |---|---|---|---|
    | SBF | 262,303（段階Aから） | 190,592 | 778,580（枠の29.7%） |
    | O0 | 302,688 | 195,431 | 453,206（枠の15.0%） |

    - anchorは、7本で初めてSBFのほうが少ない（−2.5%）。offsetは1.72倍残した。
    - 7本を並べると、offsetの倍率はλによらず1.72〜2.06倍の幅にあり、anchorの差はλで変わる（λ0.0006で−2.5%、λ0.002で7.3〜16.3%、λ0.008で26.5〜43.8%）。
    - 1つあたりのバイトは、offsetでSBFのほうが少ない（2.44 B、O0は2.57 B）。特徴はanchor 1つ16.99 B（O0は16.89 B）。
  - PSNRの差の推移：

    | 回 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 |
    |---|---|---|---|---|---|---|
    | SBF − O0（dB） | −0.190 | −0.270 | −0.383 | −0.373 | −0.289 | −0.308 |

    - SBFは、最初から最後までO0を下回った。最後の5,000回の伸び（30,000 − 25,000）は、SBF +0.114 dB、O0 +0.133 dB。
  - H42の判定は、9 runが揃ってから（事前規則）。
  - 8本目（SBF・kitchen・λ0.0006・seed 0、9.0 GB）が、02:23:39に始まった（[o4oi4ueu](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o4oi4ueu)）。E070とE071は、まだ空き待ち（17.0 GB）。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.shared_render_film` が自動生成）

段階A：開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：

| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | FiLMのRMS（γ − 1, β：opacity / 共分散 / 色） | W&B |
|---|---|---|---|---|---|---|---|---|
| counter | A0 | 29.027 | 0.9104 | 0.1979 | 302688 |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ni6c6mz5) |
| counter | A-S128 | 28.735 | 0.9083 | 0.1979 | 261771 | -0.292 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nvfvccgm) |
| counter | A-S128F | 28.921 | 0.9101 | 0.1949 | 262303 | -0.106 | 0.55, 0.24 / 0.36, 0.63 / 0.66, 0.70 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lh11jyq7) |
| kitchen | A0 | 30.899 | 0.9249 | 0.1296 | 347723 |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toqvsktl) |
| kitchen | A-S128 | 30.779 | 0.9259 | 0.1275 | 314851 | -0.120 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2juv1t3z) |
| kitchen | A-S128F | 30.800 | 0.9264 | 0.1260 | 316768 | -0.100 | 0.45, 0.23 / 0.45, 0.57 / 0.58, 0.63 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vz2y2vh8) |
| bonsai | A0 | 31.712 | 0.9410 | 0.1925 | 529534 |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/392es1nf) |
| bonsai | A-S128 | 31.796 | 0.9428 | 0.1873 | 409600 | +0.084 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toozbrm9) |
| bonsai | A-S128F | 32.044 | 0.9446 | 0.1842 | 409173 | +0.332 | 0.53, 0.23 / 0.34, 0.59 / 0.62, 0.65 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqcr3pjg) |

3シーンの平均（PSNR / SSIM / LPIPS / anchor）：A0 30.546 / 0.9254 / 0.1733 / 393315、A-S128 30.437 / 0.9257 / 0.1709 / 328741、A-S128F 30.588 / 0.9270 / 0.1684 / 329415

- G42a（A-S128F ≥ A0 − 0.10 dB）：**成立**（+0.042 dB）

段階B：COSAのfloat（SBF 7/9 run、seed 0）：

| シーン | λ | O0：PSNR / SSIM / LPIPS / MB | SBF：PSNR / SSIM / LPIPS / MB | サイズ SBF/O0 − 1 | ΔPSNR dB | streamの差（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル / 描画MLP、KB） |
|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.777 / 0.9149 / 0.1932 / 5.743 | 29.469 / 0.9149 / 0.1877 / 6.471 | +12.68% | -0.308 | -63.5 / +736.1 / +14.7 / -8.5 / +8.6 / +0.0 / -12.8 |
| counter | 0.002 | 29.459 / 0.9023 / 0.2180 / 3.200 | 29.180 / 0.9078 / 0.2006 / 3.837 | +19.90% | -0.279 | +97.0 / +412.7 / +1.0 / +7.2 / +47.6 / +0.0 / -12.8 |
| counter | 0.008 | 28.254 / 0.8608 / 0.2861 / 1.149 | 28.368 / 0.8788 / 0.2523 / 1.535 | +33.63% | +0.114 | +154.6 / +148.1 / +17.8 / +9.5 / +3.7 / +0.0 / -12.8 |
| kitchen | 0.0006 | 31.779 / 0.9280 / 0.1276 / 6.108 | — | — | — | — |
| kitchen | 0.002 | 31.166 / 0.9172 / 0.1493 / 3.034 | 31.050 / 0.9208 / 0.1379 / 3.880 | +27.88% | -0.116 | +116.9 / +523.8 / +18.2 / +4.6 / +63.4 / +0.0 / -12.8 |
| kitchen | 0.008 | 29.408 / 0.8795 / 0.2218 / 0.990 | 29.635 / 0.8921 / 0.1906 / 1.363 | +37.59% | +0.226 | +25.0 / +146.0 / +35.7 / +8.2 / +76.9 / +0.0 / -12.8 |
| bonsai | 0.0006 | 32.991 / 0.9466 / 0.1871 / 5.016 | — | — | — | — |
| bonsai | 0.002 | 32.343 / 0.9363 / 0.2072 / 2.582 | 32.414 / 0.9424 / 0.1924 / 3.263 | +26.39% | +0.071 | +93.3 / +457.5 / -16.1 / +0.1 / +57.8 / +0.0 / -12.8 |
| bonsai | 0.008 | 30.434 / 0.9014 / 0.2647 / 0.972 | 30.901 / 0.9187 / 0.2333 / 1.343 | +38.22% | +0.467 | +119.8 / +147.6 / +6.9 / +7.9 / +18.8 / +0.0 / -12.8 |

- H42：SBFの9 runが揃ってから（事前規則）

<!-- results:end -->
