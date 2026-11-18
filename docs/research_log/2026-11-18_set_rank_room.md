# 2026-11-18 Set-R：roomでは順位のラベルが画質の関門に届かない。slotの番号は「休ませるslot」の印でもあった（E031、G31a不成立）

## 何をしたか

- [E031](../experiments/E031_set_rank_codec.md)（Set-Rの段階B）を事前登録した。
  - Orbit-Tの上で、描画の行を有効なoffsetの中での順位で割り当て、有効なslotを順位の順に先頭へ詰める（`gsclab.models.cosa_orbit_rank`）。
  - 試運転（playroom、解像度1/4）で、maskの費用がH(K)まで下がること（2.85 bits/anchor、H(K) 2.82）と、`decode_check`が通ることを確かめた。
- その前提として、roomの順位のScaffold-GS 15Kで関門G31a（公式 − 0.10 dB）を確かめた。

## 結果

| renderer | PSNR | SSIM | LPIPS | anchors |
|---|---|---|---|---|
| 順位のラベル（room） | 31.194 | 0.9225 | 0.2042 | 260,707 |
| 公式（room） | 31.404 | 0.9236 | 0.2031 | 318,846 |

- **G31a不成立**（−0.210 dB、関門−0.10 dB）。段階Bの6 runは回さない。
- playroom（E030）の−0.067 dBに比べて、損が3倍になった。

## 分かったこと

- 公式のScaffold-GS 15Kでは、offsetの半分ほどが初期値の0のまま一度も動かない（room 55.2%、playroom 50.0%）。

  | checkpoint | 0のまま動かなかったoffset | anchorあたり（10 slot中） |
  |---|---|---|
  | room 公式 | 55.2% | 5.52 |
  | room 順位のラベル | 1.8% | 0.18 |
  | playroom 公式 | 50.0% | 5.00 |
  | playroom 順位のラベル | 0.8% | 0.08 |

- 公式では、そのslotの行がそのanchorに対して不透明度 ≤ 0を出し、描画されないので勾配も来ない。slotの番号のおかげで、anchorごとに使うGaussianの数を変えられる。COSAの段では、maskがこの休んだslotを切る。
- 順位のラベルでは、行がoffsetの位置で決まるので、休んでいたoffsetにも生きた行が回ってきて、休ませておけない。anchorの数も最初の成長（2,000 iter）から少なくなった。
- つまり、slotの番号の役目は2つある：(1) 描画の行のラベル、(2) anchorごとに使う数を変えるための休みの印。共有のヘッド（E014・E015・E017）は(1)と行ごとの表現力を失い、順位のラベル（E030・E031）は(2)を失った。

## 3案の状態

- Orbit：O3を方法とし、E023（開発に使っていない9シーン）で評価中（54 runのうち5 run）。
- ReCo：E029で、開発に使っていない9シーンの余地を調べている（27 runのうち3 run）。counterの2 runとflowersの1 runは、どれもΔが2%を超えた。判定は7シーンの平均で行う。
- Set：Set-Rは、Scaffold-GSの段で休みの印を持てないところで止まった。次の候補は、Scaffold-GSの段から「生きているか」を学ぶmaskを持たせ、生きたoffsetの中での順位をラベルにする形。上限が2〜3.5%と小さいので、OrbitとReCoの判断の後に回す。
