# 2026-12-23（夕方）：E085のシーンの記憶（S）が、取っておく100シーンで2つのseedとも揃った（FMより5.4%少ない）。E077とE074のλ1e-4のseed 1も揃い、学んで送る表は、同じ大きさのMLPとほとんど変わらなかった

- 書いた時刻：2026-12-23 16:58
- 前の記録：[2026-12-22_memory_candidates_coder.md](2026-12-22_memory_candidates_coder.md)
- どの数字も、判定に使わない記述である。判定は、それぞれのノートの規則どおり、取っておくシーンで、2つのseedで行う。

## E085：シーンの記憶（S）

### devのM・MS・S（[ノート](../experiments/E085_fcgs_scene_memory.md)の12-22 05:08と12-23 00:17の項）

- 3つのarmの候補：
  - M（E084）：同じ部分の先の段の行のうち、3次元で近い64行。
  - MS：Mの頭のまま、シーンの前の部分の行も候補にする（学び直さない）。
  - S：MSと同じ候補で、頭を学び直す。
- devの20シーン、主な記号の理想のビット（シーンごとの平均 ± SE、正のシーンの数）：

  | 比べ | seed 0 | seed 1 |
  |---|---|---|
  | S vs FM | +5.608 ± 0.338%（20/20） | +5.571 ± 0.337%（20/20） |
  | M vs FM | +4.252 ± 0.194%（20/20） | +4.215 ± 0.194%（20/20） |
  | MS vs M | +1.201 ± 0.229%（14/20）（[3g76iojr](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3g76iojr)） | （Mのseed 1のdevの評価の後） |
  | S vs M | +1.418 ± 0.262%（19/20）、合計+2.017% | +1.417 ± 0.262%（19/20）、合計+2.017% |

- seed 0では、SのMに対する節約の約85%が、学び直さないMSで得られた。学び直しの分（S vs MS、+0.221%）は、主に後ろの部分の段0の行にある。
- S vs Mは、2つのseedでほとんど同じだった（シーンごとの差は−0.001 ± 0.009ポイント）。

### 取っておく100シーン（heldout100e。実バイトも測る）

- heldout100eは、この実験の規則で引いた100シーンである。設計の判断には使っていない。
  - 部分が2つ以上のシーンが60、1つが40で、207部分、約1億5,597万個のGaussianである。
- 全体の復号の確かめ（[f3e3253i](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f3e3253i)、8 GB）が通った。記号・候補・前の部分の位置が、符号器と復号器で一致した。
- SのFMに対する節約（主な記号の理想のビット。各seedのSは、同じseedのFMと比べる）：

  | 部分 | seed 0（[wgk6drla](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wgk6drla)） | seed 1（[csyehi4j](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/csyehi4j)） | devのseed 0 |
  |---|---|---|---|
  | 全部分 | +5.453 ± 0.130%（100/100）、合計+6.119% | +5.409 ± 0.131%（100/100）、合計+6.091% | +5.608%、合計+6.192% |
  | 部分0 | +3.780%（100/100） | +3.741%（100/100） | +3.284% |
  | 部分1以降 | +10.892 ± 0.305%（60/60） | +10.852 ± 0.306%（60/60） | +10.175% |

- 部分1以降でいちばん減ったのは段0の行（Mでは候補がない行）で、FMより12.1〜12.2%少なかった。
- Sのseed 1 vs seed 0（同じ行）は+0.064 ± 0.012%（理想のビット）で、seedの差は小さい。
- 算術符号のビット／理想のビットは、2つのseedとも1.0168だった。
  - feaは1.104で、E077のFM（heldout100b、1.084）より上乗せが大きい。ただし、シーンの集合とモデルが違う。
  - 判定（H85-S：S vs M、H85-E：MS vs M）は、実バイトで読む。Mの評価は、同じ行でMとMSを符号化するので、上乗せの違いもそこで分かる。
- 次の順番：
  1. Mのseed 0のheldout100eの評価（[6fulah0a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6fulah0a)、16:53から。MとMSを符号化する）
  2. Mのseed 1のdevの評価
  3. Mのseed 1のheldout100eの評価
  4. 第2段の判定（基準1〜4）
- 時間の見込み：
  - devでは、Mの評価（11,626秒）が、Sの評価（6,878秒と10,495秒）より長かった。
  - heldout100eのMのseed 0の評価は、12-24の日中から夜ごろに終わる見込みである。

## E084：Mのseed 1（[ノート](../experiments/E084_fcgs_memory_form.md)の12-23 00:16の項）

- [w8qepvl6](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w8qepvl6)：M vs FMは+4.215 ± 0.194%（20/20、合計+4.226%）で、seed 0は+4.252%だった。
- 続いて、MCのseed 1（[6y9m3i8s](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6y9m3i8s)、00:14から）を学んでいる。
  - そのあと、RとLのseed 1が続き、12-26の朝ごろに揃う見込みである。
  - 揃ったら、第1段を2つのseedで読む。

## E077：λ1e-4のseed 1（heldout100b。[ノート](../experiments/E077_fcgs_part_token.md)）

- λ1e-4のseed 1の4本が揃った：FM（[kd7ziba5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kd7ziba5)）、FMpT（[h539xh0y](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h539xh0y)）、FDpT（[7paz11t8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7paz11t8)）、FDrpT（[wbutbewz](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wbutbewz)）。
- 主な記号のビット＋Tokenのビット（理想のビット。2つのseedの平均。シーンごとの平均 ± SE、正のシーンの数）：

  | 比べ | λ1e-4 | λ4e-4 |
  |---|---|---|
  | FMpT vs FM（H77-T） | seed 1だけ：+0.768 ± 0.022%（100/100） | +0.786 ± 0.018%（100/100） |
  | FDpT vs FMpT（H77-D） | −0.108 ± 0.003%（0/100） | −0.110 ± 0.003%（0/100） |
  | FDpT vs FDrpT（H77-D） | +0.042 ± 0.003%（94/100） | +0.012 ± 0.002%（67/100） |
  | FDrpT vs FMpT | −0.149 ± 0.003%（0/100） | −0.122 ± 0.003%（0/100） |

- λ1e-4のseed 0のFMは、e077cで回し直す。12-21に、FCGSの符号化の関数のときに止まったためである。
- λ16e-4の8本が始まった（最初はFMのseed 0、[sbv4jw1a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sbv4jw1a)、12:00から）。24本のうち15本が終わった。

## E074：λ1e-4のseed 1（dev。[ノート](../experiments/E074_fcgs_geo_context.md)）

- devの20シーンのgeo：

  | arm | geo（ビット/個） | G0に対する減り（seed 1） | 同じ比べ（seed 0） |
  |---|---|---|---|
  | G0（[v6uddjx3](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v6uddjx3)） | 54.961 | — | — |
  | VD（[6czylh2t](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6czylh2t)） | 53.506 | 2.648% | 2.606% |
  | VR（[bis2lwzb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bis2lwzb)） | 53.501 | 2.657% | 2.601% |
  | VM | lane cで学んでいる（[0c6s1ojc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0c6s1ojc)、06:40から） | | |

- VD（学んだ辞書）とVR（乱数で固定した表）の差は、2つのseedとも0.01%以内だった。
  - λ4e-4では、2つのseedとも、VDとVRは、同じ大きさのMLP（VM）より少し多かった。
- G0は、2つのseedとも、E069のFMのgeoと0.06%以内で同じである。
- 残りの学びは5本（λ1e-4のVMと、λ1.6e-3の4本）である。
  - lane dは、λ1.6e-3のVD（[d8jyq4nb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d8jyq4nb)、08:52から）を学んでいる。
  - そのあと、heldoutの評価（FMの6本、V*の24本）と、復号の時間の測りがある。

## テーマとしての読み（下からと上から）

- 下から：
  - Sの節約は、取っておく100シーンでも、devとほぼ同じ大きさだった（FMより約5.4%、部分1以降は約10.9%）。2つのseedの差も小さい。
    - FMに対する節約について、devを見て決めたこと（E084の候補の選び方や学びの長さなど）が、devの数字を大きく見せていたのではない。
  - いちばん減ったのは、後ろの部分の段0の行である。部分の中に先に復号した行がないので、近い行は前の部分にしかない。
  - 学んで送る表（E074のVD・VR、E077のFDpT・FDrpT）は、λ1e-4のseed 1でも、同じ大きさのMLPや乱数で固定した表と0.2%以内でしか違わなかった。
- 上から：
  - 動画の符号化では、新しいフレームの最初のブロックも、前に復号したフレーム（参照ピクチャ）から予測できる。後ろの部分の段0の行は、これに当たる。Mは「同じフレームの中」だけを参照する形で、Sは参照を前の部分に広げた形である。
  - LZ77やスクリーンコンテンツのintra block copyも、復号器がすでに持っている所から写す。どれも、写す元はそのシーン（そのファイル）の中身である。
- 合わせると、前回の読み（効く辞書は、復号器がシーンを復号しながら作り、3次元の位置で引く辞書）は、取っておくシーンでも崩れていない。
  - 判定は、実バイトのS vs Mで読む（第2段）。
  - 次の実験も、この読みを確かめる：E087（窓：段の中の先の区切りと前の部分）、E088（写すことと、同じ大きさのパラメトリックな文脈の比べ）。

## GPUの見通し

- いまの5つのjob（20.5 GB）：
  - E074のlane c：VM（λ1e-4・seed 1、06:40から）
  - E074のlane d：VD（λ1.6e-3・seed 1、08:52から）
  - E077：FM（λ16e-4・seed 0、12:00から）
  - E084：MC（seed 1、00:14から）
  - E085：M（seed 0、heldout100e、16:53から）
- 手のprobe（codecp・e086p・e083p）と、E086〜E090は、空きを待っている。
  - e085の評価が終わると、GPUの順番ではe077c（FM、λ1e-4・seed 0、3.5 GB）が次である。

## 次

- 見張りの知らせごとに記録する：
  - E085：Mのseed 0のheldout100eの評価 → Mのseed 1のdevとheldout100eの評価 → 第2段の判定。
  - E084：MC・R・Lのseed 1 → 第1段の読み。
  - E077：λ16e-4の8本と、e077cのFM（λ1e-4・seed 0）→ 24本での判定。
  - E074：seed 1の学び5本 → heldoutの評価 → 判定。
- 待っている問い：回転の正規化の件と、feaの死んだチャネルの符号化の直し（テーマ外。ユーザーの返事を待つ。実験はしない）。
