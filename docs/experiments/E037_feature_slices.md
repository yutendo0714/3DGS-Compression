# E037：DCAEの確率モデルの形（形1b）— 特徴をチャネルのスライスに分けて順に復号し、各スライスの事前分布を「文脈＋先に復号したスライス」で問い合わせる（辞書あり・なし）。開発用の3シーンでの予備実験

- 作成：2026-11-22 11:47（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（seed 0で判定。2 seedの判定はE043のpart cで、H37-S・H37-Dとも不成立。Aの段の後の読み直しはE053の部分b）
- 位置付け：
  - 新テーマ（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7）の筋A（シーンごと、問い合わせを豊かにする）。
  - DCAEの辞書は、ハイパープライアと**先に復号したスライス**からの問い合わせで読む。COSAの特徴の確率モデルは、32チャネルをすべて1つの文脈cから同時に予測し、チャネルの間の自己回帰を持たない。[E033](E033_dict_context.md)（形1）は、辞書をcだけで問い合わせる。この実験は、DCAEの問い合わせの形（スライス）をそのまま入れる。
  - [E034](E034_context_headroom.md)の最初のrun（counter λ0.002、学習なし）では、特徴のチャネルの自己回帰（4群）が、足せる材料の中で最も大きかった（ファイルの約0.77%）。同じrunで、辞書のブロックは同じ大きさのMLPのブロックより小さかった（0.08%と0.15%）。学習済みの属性に後から足す測定なので、学習の中での作り直しは見ていない。
  - 先行の学習なしの測定（Orbitの筋、2026-11-17）：[E027](E027_orbit_ar.md)・[E028](E028_orbit_ar_hard.md)は、学習済みのO3（room・playroom）で、チャネルの組の自己回帰を後から当てはめた。重みの費用を引く前の節約は、λ0.0006で特徴の約1.1%、λ0.002で約0.6%、λ0.008でほぼ0。重みの費用（2〜11 KB）を引くと、ほぼ0かマイナスで、そのときは「学習はしない」とした。
  - この実験で学習で確かめる理由：(1) 新テーマの形として、DCAEの問い合わせ（スライス）が辞書と組み合わさる形を確かめる必要がある（E033との2 × 2）。(2) スライスのheadはCOSAの特徴のheadを置き換えるので、正味の重みの増分は約2.2 KBと小さい（E027・E028の補正のモデルは、COSAのheadに足していた）。(3) 学習では、Orbitの回転がスライスの順序に合わせて座標を選べる（回転と自己回帰の共適応）。学習なしの測定は、これを見ない。
  - E033と合わせて2 × 2になる：{スライスなし, あり} × {辞書なし, あり} = O3（E023）・OD（E033）・OS・OSD。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

- モデル：[`gsclab.models.cosa_orbit_slices`](../../src/gsclab/models/cosa_orbit_slices.py)（Orbitの一般形を継承。回転とチャネル別ステップでO3）。
  - 特徴（Orbitの符号化の座標y = f Qᵀ）を4つのスライス（各8チャネル、チャネルの番号の順）に分ける。スライスjの平均とスケールの番号は、自分のhead（入力 [c, ŷ_<j]、隠れ層32、GELU）で予測する。ŷは復号した値（学習では同じ値をstraight-throughの勾配で使う）。
  - これらのheadは、COSAの特徴のhead（送らなくなる）の代わりに送る（fp16、約13.7 KB。COSAのheadは約11.5 KB）。
  - 辞書（OSDだけ）：表D（64項目 × 8次元）、キーの射影とFFN（8 → 32 → 24）は全スライスで共通、問い合わせの射影はスライスごと。スライスjの入力のcの部分に、FFN(softmax(Q_j[c, ŷ_<j] (D W_K)ᵀ/τ) D)を足す（FFNの最後の層は0から）。約5.6 KBを送る（E033の辞書とほぼ同じ大きさ。結果を見る前に決めた。調整はしない）。
  - 容器：特徴のstreamの中に、スライスごとのrANSのstream（各4バイトの長さの後）を並べる。復号器はスライスの順に復号する。圧縮のときは、Orbitの座標の畳み込みと一緒にheadも畳み込む（ŷの列を÷d、スライスjの平均の行を×d）。
- 系：

  | 系 | 中身 | run |
  |---|---|---|
  | O3 | Orbit-T | E023 |
  | OD | O3＋辞書（cで問い合わせる） | E033 |
  | OS | O3の設定＋`--variant orbit_slices`、`model.feat_slices=4 model.slice_hidden=32` | **新規** |
  | OSD | OSの設定＋`model.slice_dict_entries=64 model.slice_dict_dim=8 model.slice_dict_hidden=32` | **新規** |

- シーン：counter・kitchen・bonsai。λ = 0.0006、0.002、0.008。seed 0。新規は18 run。公式のScaffold-GS 15Kから始める（E023と同じ）。
- 実装の確認（テスト、[`tests/test_gsclab.py`](../../tests/test_gsclab.py)）：
  - スライスを切ると（`feat_slices=0`）、Orbit-Tと1バイトも違わない。
  - 入れると（辞書あり・なし）、スライス1の予測がスライス0の値で変わる。圧縮→新しいモデルへの復号で、特徴は畳み込んだ値から半ステップ以内。台帳は全体を覆い、確率モデルのバイトは「headの重みの数 − COSAの特徴のheadの重みの数」のちょうど2倍だけ変わる。圧縮のあと、畳み込みは元に戻る。
  - 学習のレートの勾配が、各head・辞書・特徴・Orbitの回転に届く。
- 試運転（キューの最初、counter、解像度1/4、λ = 0.002、1,500 iter、maskの確定を1,000 iterに早める。OSDで）：学習 → 圧縮 → 復号 → 評価が通り、台帳と`decode_check`が通ることを確かめてから、本番に進む。

## 評価と判定基準（事前固定）

- E023・E033と同じ：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。
- **H37-S（チャネルのスライス）**：OS vs O3の3シーンの平均曲線で、PSNRのBD-rate ≤ −1%、かつSSIM・LPIPSのBD-rate ≤ 0。
- **H37-D（スライスの問い合わせで読む辞書）**：OSD vs OSで、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0。
- 系ごとに9 runが揃った時点で判定する（H37-DはOSとOSDの両方）。外れ値は除外しない。

判定：

- H37-S成立 → 「DCAEのスライスの問い合わせは、COSAの特徴の確率モデルを豊かにする」と記録する。スライスの数・順序（Orbitの回転が順序を学べること）・自分の先のstream（E034のV2）を問い合わせに足す形を、次に設計する。最終の評価（10シーン）に進む形を選ぶ。
- H37-D成立 → 「スライスで問い合わせると、シーンごとの辞書が送る費用を超えて効く」と記録する。シーンをまたいだ辞書（筋B、E035の後）で、送る費用を消す形を設計する。
- どちらも不成立 → 記述の数字（streamごとのバイト、headの費用、辞書の注意の重みの偏り）で、どこで失ったかを分けて記録する。筋Aの次の形（スライスに自分の先のstreamを足す、近傍の2パス）と、筋B・Cを続ける。

記述（判定に使わない）：シーンごとのBD-rate、同じλでのサイズとPSNRの差、streamごとのバイト（特徴のheadの費用を含む）、ODとの比較（2 × 2の交互作用）、辞書の注意の重みの使われ方。

## 実行

- tmux `e037`、`scripts/train/queue_E037.sh`：試運転 → λ0.002の6 run（3シーン × OS・OSD）→ λ0.008 → λ0.0006。
- 1本ずつ、ほかのキューの横で回す（`gsclab.gpuroom`で空きを確かめて予約し、`GSCLAB_GPU_FRACTION`で上限をかける）。E035の段階Aの後に始める。

## 経過（判定に使わない）

- 2026-11-23 01:11、E035の段階Aの終わりを待っていたキュー（tmux `e037`、まだ何も回していない）を止めた。
  - 理由：GPUは計算の量で頭打ちになっていて、並べて回しても全体は速くならない（[E040](E040_warmstart_screen.md)の後の整理）。2本目の枠を、E038（G35aが成立したとき）・E041・E037で取り合うと、どれも終わるのが遅れる。
  - 再開：G35aの判定（E035の段階Aの9 runの後）を見て、2本目の枠の順番を決めてから、同じ台本で始める。台本と判定基準は変えない。
- 2026-11-23 02:36、同じ台本で再開した（tmux `e037`）。E035のG35aは不成立で、E038は回さない（[E035の結論](E035_shared_render.md)）。各runは、E033・E041のジョブの横にGPUの空きができたときに始まる。
- 02:37、試運転が、GPUメモリの上限（5 GB）で落ちた（学習の最初のiterationの、特徴のビットの計算）。
  - 原因：スライスのheadは、毎iterationすべてのanchor（counterで約30万）を通り、その活性化（注意の重み、FFNとheadの隠れ層）を逆伝播のために保持する。4つのスライスで、O3よりおよそ2 GB多い見積もり。
  - 対処1：スライスのheadの内側の活性化を、逆伝播で計算し直すようにした（`torch.utils.checkpoint`）。値と勾配は同じ（テスト`test_orbit_slices_recomputed_heads_give_the_same_values_and_gradients`）。
  - 対処2：試運転の上限を6.5 GBにした（ピークのメモリを記録する）。本番のrunは、まず予定の上限（O3の見積もり＋1 GB）で回し、結果なしで止まったら、1.5 GB足して1回だけ回し直す（[`queue_E037.sh`](../../scripts/train/queue_E037.sh)）。
  - 系・設定・判定基準は変えていない。02:45に試運転をやり直した。
- 02:58、試運転が通った（学習 → 圧縮 → 復号 → 評価、台帳7,284,522 B、`decode_check`は全streamで半ステップ以内・maskは一致）。ピークのGPUメモリは3.63 GiB（PyTorchの確保は4.87 GiB）。本番のrunは、E033かE041の枠が空くのを待つ。
- 03:11、GPUの順番を決めた（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)、`gsclab.gpuroom`が守る）：E033 → E042 → E041 → E037 → E039。E037の本番のrunは、先のキューが空きを待っていないときに始まる。

- 2026-11-29 16:48、GPUの順番を、E049の後、E046・E048の前に移した（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)。共有の確率モデルの得は、送らずに済む確率モデル（39 KB、ファイルの0.7〜4%）の分だけで、合い方が完全でもBD-rateで約−2%（約+0.02 dB）が上限。E050では合い方はシーンごとのものより悪かった。E037・E049は文脈の情報を足す形で、E034が見た余地の一番大きい側にある。[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)）。試運転は11-23に通っているので、キューはOS・OSDのrunから始める。判定基準は変えていない。
- 2026-12-02 02:21、本番の最初のrun（OS counter λ0.002 seed 0）を、02:18:53に始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rgowqxt7)）。E049のキューが02:16に終わって空いた枠に、GPUの順番どおり入った。学習の手順（codec30k）は、比べる系と同じで、事前登録のままである。
- 12-02 04:13、OS counter λ0.002 seed 0が04:07に終わった（学習1.72時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rgowqxt7)。台帳と`decode_check`が通った。記述。判定は18本ずつが揃ってから）。
  - 29.494 dB / 3.057 MB。同じseed 0どうしの、同じサイズでの差：O3より+0.101 dB（PSNR +0.081 dB、サイズ −1.72%）、O0より+0.074 dB、[E047](E047_geo_context.md)のGDより+0.031 dB。
  - O3とのstreamの差：特徴 −43.6 KB、latent −15.3 KB、確率モデル +2.2 KB（スライスのhead）、合計 −53.5 KB。最後の剪定の後の量子化のスケールの落ちは−0.02（25,000→30,000回でPSNR +0.15 dB）。
  - 04:08に、OSD counter λ0.002 seed 0を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q8hxholk)）。
- 12-02 06:33、OSD counter λ0.002 seed 0が06:26に終わった（学習2.27時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q8hxholk)。台帳と`decode_check`が通った。記述）。
  - 29.471 dB / 3.052 MB。同じseed 0どうしの、同じサイズでの差：OSより−0.021 dB（PSNR −0.023 dB、サイズ −0.16%）、O3より+0.081 dB、O0より+0.053 dB、ODより+0.014 dB、GDより+0.010 dB。
  - OSとのstreamの差：特徴 −7.7 KB、確率モデル +5.6 KB（シーンごとに送る辞書とそのブロック）、latent +1.7 KB、合計 −5.0 KB。復号済みのスライスで引く辞書は、特徴を少し減らしたが、辞書を送る分でほぼ相殺された（1点だけ）。
  - 06:28に、OS kitchen λ0.002 seed 0を始めた（9.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pm8kt3jy)）。
- 12-02 08:52〜12-03 08:55、作業のセッションが切れて、記録していなかった。キューは止まらず、失敗したrunはない。12-03 09:00に、終わった時刻（`results.json`の時刻）を添えて、下にまとめて書いた。
  - どれも台帳と`decode_check`が通った（全streamで半ステップ以内、maskは一致）。
  - 同じサイズでの差はseed 0どうしで、kはO3のseed 0の曲線のその点の傾き（記述。判定は各系のseed 0の9本が揃ってから。2 seedでの読み直しは[E043](E043_two_seeds.md)）。学習の時間は、始めから`results.json`まで。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs O3 | vs O0 | vs OD | vs GD | vs OS | W&B |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 12-02 08:47 | OS | kitchen | 0.002 | 2.32 | 31.141 / 2.920 | −0.024 | +0.023 | −0.008 | −0.004 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pm8kt3jy) |
    | 12-02 12:27 | OSD | kitchen | 0.002 | 3.64 | 31.156 / 2.922 | −0.010 | +0.037 | +0.007 | +0.010 | +0.015 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gbuew8kx) |
    | 12-02 16:13 | OS | bonsai | 0.002 | 3.74 | 32.264 / 2.468 | −0.060 | −0.012 | −0.027 | −0.084 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3wbwdf1i) |
    | 12-02 20:53 | OSD | bonsai | 0.002 | 4.64 | 32.279 / 2.491 | −0.059 | −0.010 | −0.026 | −0.083 | +0.001 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bc2ofax2) |
    | 12-02 23:27 | OS | counter | 0.008 | 2.53 | 28.271 / 1.069 | +0.538 | +0.131 | +0.004 | −0.017 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k9vd0pdn) |
    | 12-03 02:41 | OSD | counter | 0.008 | 3.21 | 28.189 / 1.074 | +0.449 | +0.042 | −0.085 | −0.106 | −0.089 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/owgv4ou5) |
    | 12-03 05:24 | OS | kitchen | 0.008 | 2.71 | 29.337 / 0.936 | +0.039 | +0.021 | −0.058 | −0.072 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4mtv4zcw) |

  - counter λ0.008のO3（seed 0）は、学習の終わりに崩れた点である。そのため、vs O3の+0.538と+0.449は、O3の側が低いことによる。
  - OSD − OSのstreamの差（特徴 / latent / 確率モデル / 合計、KB）：kitchen λ0.002は−2.3 / −9.1 / +5.6 / +1.5、bonsai λ0.002は+2.0 / +28.0 / +5.6 / +23.2、counter λ0.008は+2.2 / +9.1 / +5.6 / +5.0。
    - 最初の点（counter λ0.002）で見えた特徴の−7.7 KBは、ほかの3点では続かない。
    - OSD vs OSの同じサイズでの差は、4点で−0.021・+0.015・+0.001・−0.089 dB。辞書の得は、まだ見えない。
  - 12-03 05:27に、OSD kitchen λ0.008 seed 0を始めた。seed 0の残りは、これを入れて9本である。
- 12-03 09:43、OSD kitchen λ0.008 seed 0が09:34に終わった（学習4.11時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yfqx0bi8)。台帳と`decode_check`が通った。記述）。
  - 29.373 dB / 0.953 MB。同じseed 0どうしの、同じサイズでの差：OSより+0.006 dB（PSNR +0.037 dB、サイズ +1.87%）、O3より+0.046 dB、O0より+0.027 dB、ODより−0.052 dB、GDより−0.066 dB。
  - OSとのstreamの差：特徴 +13.1 KB、確率モデル +5.6 KB、latent −1.3 KB、合計 +17.5 KB。
  - OSD vs OSの同じサイズでの差は、5点で−0.021・+0.015・+0.001・−0.089・+0.006 dB（平均−0.018 dB）。
  - 09:41に、OS bonsai λ0.008 seed 0を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/moc5y4ap)）。seed 0の残りは8本である。
- 12-03 12:20〜21:57、作業のセッションが切れて、記録していなかった。12-03 22:03に、終わった時刻（`results.json`の時刻）を添えて書いた。どれも台帳と`decode_check`が通った。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs O3 | vs O0 | vs OD | vs GD | vs OS | W&B |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 12-03 12:49 | OS | bonsai | 0.008 | 3.14 | 30.431 / 0.946 | +0.028 | +0.051 | −0.032 | −0.124 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/moc5y4ap) |
    | 12-03 15:46 | OSD | bonsai | 0.008 | 2.92 | 30.364 / 0.945 | −0.038 | −0.015 | −0.097 | −0.189 | −0.066 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qwxrm42m) |
    | 12-03 17:07 | OS | counter | 0.0006 | 1.33 | 29.860 / 5.556 | +0.030 | +0.107 | −0.000 | +0.005 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2y1vlpbv) |
    | 12-03 18:53 | OSD | counter | 0.0006 | 1.73 | 29.243 / 5.527 | −0.584 | −0.506 | −0.613 | −0.608 | −0.613 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7ggrv91s) |
    | 12-03 20:25 | OS | kitchen | 0.0006 | 1.52 | 31.792 / 5.956 | +0.008 | +0.034 | +0.124 | +0.033 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ty44697l) |

  - OSD counter λ0.0006は、学習の最後の5,000回で崩れた。25,000回のテストのPSNRはOSと同じ（29.771 vs 29.786 dB）で、30,000回で29.243 dBに落ちた（OSは29.860 dB）。O3のcounter λ0.008 seed 0、E047のG、E049のGDNと同じ、学習の終わりの崩れである。
  - OSD vs OSの同じサイズでの差は、7点で−0.021・+0.015・+0.001・−0.089・+0.006・−0.066・−0.613 dB。
  - 12-03 21:52〜21:56のどこかでマシンが再起動し、tmuxのキューがすべて止まった（原因は分からない。ログの最後の書き込みは21:52、再起動は21:56）。20:27に始めたOSD kitchen λ0.0006 seed 0は、71%（21,173回）で止まった。22:00にキューを入れ直し、このrunはやり直す（キューが途中のログを`logs/failed_runs/E037/`に残して消し、同じ設定で回す）。seed 0の残りは、これを入れて3本。
- 12-04 00:16、やり直したOSD kitchen λ0.0006 seed 0が00:07に終わった（22:04:27に始めて2.05時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fwoi4a7y)。台帳と`decode_check`が通った。記述）。
  - 31.740 dB / 5.927 MB。同じseed 0どうしの、同じサイズでの差：O3より−0.039 dB、O0より−0.013 dB、ODより+0.077 dB、GDより−0.014 dB、OSより−0.047 dB（PSNR −0.051 dB、サイズ −0.48%）。
  - OSとのstreamの差：特徴 −40.2 KB、offset −6.4 KB、Gaussのスケール −3.8 KB、latent +18.0 KB、確率モデル +5.6 KB、合計 −28.7 KB。
  - OSD vs OSの同じサイズでの差は、8点で−0.021・+0.015・+0.001・−0.089・+0.006・−0.066・−0.613・−0.047 dB（平均−0.102 dB。崩れたcounter λ0.0006を除く7点で−0.029 dB）。
  - 00:09に、OS bonsai λ0.0006 seed 0を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zg7s07pi)）。seed 0の残りは、これを入れて2本。
- 12-04 02:21、OS bonsai λ0.0006 seed 0が02:14に終わった（学習2.09時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zg7s07pi)。台帳と`decode_check`が通った。記述）。
  - 32.955 dB / 4.801 MB。同じseed 0どうしの、同じサイズでの差：O3より−0.045 dB、O0より+0.008 dB、ODより+0.005 dB、GDより−0.026 dB。
  - O3とのstreamの差：特徴 −61.2 KB、offset +10.1 KB、Gaussのスケール +6.7 KB、latent −36.8 KB、確率モデル +2.2 KB、合計 −73.7 KB。
  - 02:16に、OSD bonsai λ0.0006 seed 0を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s12rsg45)）。seed 0の最後の1本で、終わったらH37-S・H37-Dを判定する。
- 12-04 07:42、OSD bonsai λ0.0006 seed 0が07:35に終わった（学習5.32時間。GPUを3つのjobで分けた時間が長かった。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s12rsg45)。台帳と`decode_check`が通った。記述）。キューは07:37に終わった。
  - 33.026 dB / 4.821 MB。同じseed 0どうしの、同じサイズでの差：OSより+0.067 dB（PSNR +0.071 dB、サイズ +0.41%）、O3より+0.022 dB、O0より+0.075 dB、ODより+0.072 dB、GDより+0.041 dB。
  - OSとのstreamの差：特徴 −8.1 KB、offset +3.8 KB、Gaussのスケール +2.9 KB、latent +12.2 KB、確率モデル +5.6 KB、合計 +19.6 KB。
  - OSDのseed 0が9本揃った。H37-Dを判定した（下の「結論」）。

## 結論

### H37-S（2026-12-04 03:20に判定。OSのseed 0の9本が02:14に揃った）

- **H37-S：成立**（事前の規則どおり）。OS vs O3の3シーンの平均曲線（seed 0）で、PSNRのBD-rate −2.41%、SSIM −4.15%、LPIPS −4.17%。
- 強さ（事前登録の後に決めた、雑音を見る読み方。判定には使わない。H33と同じ書き方）：
  - BD-PSNRは+0.049 dB。同じサイズでの対応のある差は+0.068 ± 0.061 dB（9点のうち6点が正、drop-oneの最小+0.010）で、平均 > 2 SEにはならない。
  - 大きい側は、O3のseed 0の崩れた点（counter λ0.008、+0.538 dB）による。この点を除くと+0.010 ± 0.019 dB（8点のうち5点が正）で、ほぼ0である。
  - 参考：OS vs ODは+0.002 ± 0.018 dB（3/9）、OD vs O3は+0.063 ± 0.063 dB。
- 読み：事前の規則では「DCAEのスライスの問い合わせは、COSAの特徴の確率モデルを豊かにする」と記録する。ただし、強さはseedの揺れの中にあり、O3の1点の崩れが判定を運んでいる（H33と同じ形）。2 seedでの読み直しは[E043](E043_two_seeds.md)のpart c（OSのseed 1、02:33に開始）、学習率を下げきった後の読み直しは[E053](E053_anneal_all_arms.md)の部分bで行う。
- 事前の分岐の「次の設計（スライスの数・順序、自分の先のstreamを問い合わせに足す形）」と「最終の評価に進む形を選ぶ」は、この2つの読み直しを見てから決める（強さが揺れの中にあるため。分岐は捨てずに、順番を後にする）。

### H37-D（2026-12-04 07:42に判定。OSDのseed 0の9本が07:35に揃った）

- **H37-D：成立**（事前の規則どおり）。OSD vs OSの3シーンの平均曲線（seed 0）で、PSNRのBD-rate −2.06%、SSIM −0.40%、LPIPS −1.46%。
- ただし、強さを見る量は、どれも逆の向きを指す（事前登録の後に決めた、雑音を見る読み方。判定には使わない）：
  - 同じサイズでの対応のある差は−0.083 ± 0.068 dB（9点のうち4点が正、drop-oneの最小−0.101）。BD-PSNRは−0.021 dB。
  - シーンごとのBD-PSNR：counter −0.055、kitchen +0.008、bonsai −0.007 dB（3つのうち2つが負）。
  - OSDの崩れた点（counter λ0.0006、OSより−0.614 dB）を除いても、−0.016 ± 0.018 dB（8点のうち4点が正）。
- 食い違いの理由：OSDのcounter λ0.0006の崩れた点が、平均の曲線の上端のPSNRを下げた（OS 31.536 dBに対してOSD 31.337 dB）。BD-rateは共通のPSNRの区間（29.346〜31.337 dB）だけを積分するので、OSDが悪い上の区間が外れ、残りの区間のPCHIPの形の差で、OSDが良く見えた。計算の作り物と読む。
- 読み：事前の規則では成立だが、辞書（OSD）の得は、同じサイズでの比べでは見えない。事前の分岐の記録（「スライスで問い合わせると、シーンごとの辞書が送る費用を超えて効く」）は、この強さでは支えられないので、その分岐の次の設計（シーンをまたいだ辞書で送る費用を消す形）は、2 seed（E043のpart c）とAの段の後（E053の部分b）の読み直しを見るまで始めない。
- 方法の注意：平均の曲線のBD-rateは、片方の曲線の端の点が崩れると、共通の区間が狭まり、向きまで変わりうる。E051からの事前登録では、同じサイズでの対応のある差と雑音を見る条件を判定に入れているので、同じ形の取り違えは起きにくい。

### 2 seedの判定（[E043](E043_two_seeds.md)のpart c。E043の規則では、seed 0と2 seedの判定が食い違ったら、両方を記録して2 seedに従う）

- H37-S（OS vs O3）：**不成立**（12-06 03:11）。2 seedの平均曲線で、PSNR −0.78%、SSIM −2.89%、LPIPS −3.28%。seed 0の成立は、O3のseed 0の崩れた点（counter λ0.008）が運んでいた。
- H37-D（OSD vs OS）：**不成立**（12-06 23:23）。2 seedの平均曲線で、PSNR −0.94%、SSIM +0.03%、LPIPS −0.68%。同じサイズでの対応のある比べは−0.037 ± 0.037 dB（10/18が正）、BD-PSNRは−0.012 dB。PSNRのBD-rateの得は、上の「食い違いの理由」と同じ計算の作り物が運んでいる。
- どちらも、seed 0の判定（成立）から2 seedの判定（不成立）に変わる。詳しくは[E043](E043_two_seeds.md)の「結果」。

### Aの段の後の読み直し（[E053](E053_anneal_all_arms.md)の部分b、2026-12-07 08:44。記述）

- Aの後どうし（18点）：OS vs O3は−0.013 ± 0.016 dB（9/18が正）、OSD vs OSは−0.010 ± 0.009 dB（6/18が正）。どちらも見える差ではない。
- 上の「読み」では、H37-Dの分岐の次の設計（シーンをまたいだ辞書で、送る費用を消す形）を、2 seedとAの後の読み直しを見るまで始めないとした。どちらでも辞書の得は見えないので、始めない。判定（seed 0で成立、2 seedで不成立）は変えない。

## 結果

（揃ってから）

<!-- results:start -->
### 集計（`python -m gsclab.analysis.feature_slices` が自動生成。開発用の3シーン、seed 0。O3 9/9、OD 9/9、OS 9/9、OSD 9/9）

| シーン | λ | O3：PSNR / MB | OD | OS | OSD | streamの差 OS − O3（特徴 / offset / Gaussのスケール / latent / 確率モデル、KB） |
|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 5.580 | 29.864 / 5.586 | 29.860 / 5.556 | 29.243 / 5.527 | +25.8 / +2.6 / +7.0 / -65.3 / +2.2 |
| counter | 0.002 | 29.412 / 3.110 | 29.468 / 3.089 | 29.494 / 3.057 | 29.471 / 3.052 | -43.6 / +3.3 / -1.2 / -15.3 / +2.2 |
| counter | 0.008 | 27.766 / 1.092 | 28.304 / 1.094 | 28.271 / 1.069 | 28.189 / 1.074 | +19.3 / +4.7 / -3.3 / -48.4 / +2.2 |
| kitchen | 0.0006 | 31.788 / 5.985 | 31.678 / 6.025 | 31.792 / 5.956 | 31.740 / 5.927 | -17.0 / +9.9 / +6.6 / -33.7 / +2.2 |
| kitchen | 0.002 | 31.180 / 2.955 | 31.167 / 2.962 | 31.141 / 2.920 | 31.156 / 2.922 | -18.7 / +4.0 / -1.7 / -23.4 / +2.2 |
| kitchen | 0.008 | 29.370 / 0.978 | 29.458 / 0.972 | 29.337 / 0.936 | 29.373 / 0.953 | -39.9 / -2.3 / +4.9 / -6.4 / +2.2 |
| bonsai | 0.0006 | 33.015 / 4.875 | 32.966 / 4.878 | 32.955 / 4.801 | 33.026 / 4.821 | -61.2 / +10.1 / +6.7 / -36.8 / +2.2 |
| bonsai | 0.002 | 32.349 / 2.509 | 32.326 / 2.526 | 32.264 / 2.468 | 32.279 / 2.491 | -15.7 / +5.1 / +2.4 / -48.2 / +2.2 |
| bonsai | 0.008 | 30.413 / 0.950 | 30.490 / 0.959 | 30.431 / 0.946 | 30.364 / 0.945 | +13.0 / -3.5 / +3.4 / -27.5 / +2.2 |

| 比較（3シーンの平均曲線） | PSNR | SSIM | LPIPS |
|---|---|---|---|
| OD vs O3 | -3.30% | -3.11% | -2.35% |
| OS vs O3 | -2.41% | -4.15% | -4.17% |
| OSD vs O3 | -4.71% | -4.77% | -5.66% |
| OSD vs OS | -2.06% | -0.40% | -1.46% |

- H37-S（OS vs O3：PSNR BD ≤ -1%、SSIM・LPIPS ≤ 0）：**成立**
- H37-D（OSD vs OS：PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0）：**成立**

<!-- results:end -->
