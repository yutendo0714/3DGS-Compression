# E003：COSA-GS int版（QAT）でのanchor latent崩壊

- 作成：2026-11-02（仮説・判定基準は結果を見る前に固定） / 状態：完了（H1支持、`seed1`は2026-11-03に追記）
- W&B：group `E003`

## 発端（E001の観察）

deep_blending/playroom、λ=0.004、同じScaffold初期値（E000）：

| | latent stream | 特徴 stream | 合計 | PSNR | `anchor_latent_coding_scale`（5K / 30K） |
|---|---|---|---|---|---|
| int（公式QAT設定） | 144 B（全シンボル0） | 740,819 B | 1,567,792 B | 30.907 dB | ≈0 / 0.020 |
| float | 137,390 B | 390,054 B | 1,351,557 B | 30.902 dB | 0.54 / 1.15 |

両者とも学習開始後500 iterでlatentの量子化スケールが4.0→約0.005へ落ちるが、floatは回復し、intは回復しない。int版は同PSNRで16%大きい。論文の表ではplayroom λ=0.004のQAT/float比は1.005なので、著者のQAT学習では崩壊していない（一方で論文の低レート点にはQATがfloatより10〜30%大きく画質も上がらない点が複数ある：truck/train/playroom/drjohnson λ=0.016 など）。

## 仮説

- **H1（メカニズム）**：学習初期にlatentの量子化スケールが極小になると、学習時の`latent + noise/scale`が巨大になり、QATの活性fake-quant（per-tensor int8、`anchor_latent_context`と`anchor_latent_entropy`の入力）がその値域に合わせられて、意味のあるlatent値を0へ丸める。latentが歪みに寄与しなくなるのでスケールを戻す勾配が生じず、崩壊が固定される。floatには活性量子化がないので回復できる。
- **H0**：崩壊は乱数による偶発で、QATとは無関係。

## 実験（playroom λ=0.004、E000のScaffoldを共有）

| run | 変更点 | 目的 |
|---|---|---|
| `int_lmb0.004_seed1` | 公式int設定、`train.seed=1` | 公式設定で崩壊が再現するか（偶発性） |
| `int_lmb0.004_qat5k` | `model.qat_start_iteration=5000`（fake-quantの開始をfloatが回復した後へ遅らせる。observerは0から観測） | H1の検証 |

## 判定基準（事前固定）

- 「崩壊」＝ latent 4本のpayload合計が全体の0.5%未満。
- `qat5k`が崩壊せず、かつ同PSNR換算でfloat run（E001 `float_lmb0.004`）比 +5%以内 → H1を支持。
- `qat5k`も崩壊 → H1を棄却（別の原因を探す）。
- `seed1`が崩壊すれば「公式設定で崩壊が再現する」、しなければ「偶発的にも起きる」と記録する。
- `qat5k`の bitstream は通常のint復号器で復号し、評価は公式の`evaluate`（復号後モデルで描画）による。

## 追記：機構の精密化と観測run（2026-11-02 20:40、qat5k・seed1の結果を見る前に記録）

崩壊したint playroomの最終checkpointで、活性fake-quant observerの値域を読んだ（drjohnsonは部分的にlatentが生きている対照）：

| 層（入力） | playroom min / max / int8 step | drjohnson min / max / int8 step |
|---|---|---|
| `anchor_latent_entropy.0.0`（幾何文脈のみ） | −0.17 / 30.0 / 0.119 | −0.17 / 32.1 / 0.127 |
| `anchor_latent_entropy.{1,2,3}.0`（幾何文脈 ⊕ 復号済みlatent） | −1146 / 1150 / **9.04** | −25 / 32 / 0.20〜0.22 |
| `anchor_latent_context.0`（latent） | −1147 / 1150 / **9.04** | −25 / 25 / 0.19 |
| `anchor_latent_fusion.0`（幾何文脈 ⊕ latent文脈） | −0.17 / 327 / **1.29** | −0.17 / 32.1 / 0.127 |
| `feat_context_entropy.0`（融合後の文脈） | −0.17 / **0.50** / 0.003 | −0.17 / 93.2 / 0.368 |

- **H1′（H1の具体化）**：int版の活性量子化はper-tensorで、`anchor_latent_entropy[1..3]`と`anchor_latent_fusion`の入力は「幾何文脈（値域 約0〜30）」と「学習時latent `latent + noise/scale`（scale→0で値域 ∝ 1/scale）」の**連結**である。scaleが小さい時期にlatent側の値域が支配的になると、共有のint8ステップが幾何文脈の値域に対して粗くなり（playroom最終状態で幾何文脈は4段階（step 9.04）、融合入力で約23段階（step 1.29））、**latentだけでなく全属性の確率モデルの文脈が潰れる**。損失を下げる方向は「latent経路を止める（値域を縮める）」ことであり、latentを復活させると再び文脈が潰れるので、崩壊が安定状態になる。
- 予測（観測runで確認）：公式int設定の学習初期（〜3K iter）で、latent coding scaleが下がる時期に`anchor_latent_entropy.{1,2,3}.0`・`anchor_latent_context.0`の値域が ∝ 1/scale で拡大し、幾何文脈の値域（約30）を10倍以上超える。floatがscaleを回復し始める2K〜2.5K iterの時点で、int版のlatent側値域は縮まない。
- 観測run：`xint_lmb0.004_obs`（`gsclab.models.cosa_int`、既定値は公式int版と同一の挙動で、observer値域を50 iterごとに`observers.jsonl`へ記録するだけ。`train.stop_iteration=3000`）。崩壊の有無は乱数・非決定性で変わり得るので、崩壊しなかった場合もその軌跡を記録する。判定基準を持たない記述的な観測であり、H1の判定には使わない（H1の判定は事前の基準どおり`qat5k`で行う）。

観測run（[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/02u4u529)、`outputs/E003/deep_blending/playroom/xint_lmb0.004_obs/observers.jsonl`）の結果：公式int設定のまま**再び崩壊した**（scale 1.6e-6 @2.5K、3K時点のlatent streamはチャネル0が36 B）。「段数」＝幾何文脈の最大値 ÷ その層の入力int8ステップ（幾何文脈が使える量子化レベル数の目安）。

| iter | latent scale（int観測run） | latent scale（float、E001） | 幾何文脈の最大値 | latent entropy stage 1 入力の値域 / step | 段数（stage 1） | 融合入力の最大値 / step | 段数（融合） |
|---|---|---|---|---|---|---|---|
| 100 | 1.25 | — | 0.30 | ±0.3 / 0.0025 | 121.68 | 0.4 / 0.002 | 146.40 |
| 300 | 0.25 | — | 0.31 | ±1.3 / 0.01 | 30.29 | 1.0 / 0.0046 | 68.57 |
| 500 | 0.0074 | 0.005 | 0.56 | ±24.8 / 0.20 | 2.86 | 15.0 / 0.06 | 9.38 |
| 1000 | 0.00052 | 0.0023 | 0.83 | ±1,420.0 / 11.18 | 0.07 | 1,169.6 / 4.61 | 0.18 |
| 1500 | 9.9e-05 | 0.0028 | 2.60 | ±3,027.2 / 23.84 | 0.11 | 1,526.4 / 6.01 | 0.43 |
| 2000 | 5.3e-06 | 0.006 | 3.69 | ±60,717.0 / 478.09 | 0.01 | 10,483.6 / 41.27 | 0.09 |
| 2500 | 1.6e-06 | 0.24 | 5.38 | ±278,409.7 / 2.2e+03 | 0.00 | 58,854.6 / 231.71 | 0.02 |
| 3000 | 2.8e-06 | 0.35 | 6.69 | ±194,720.2 / 1.5e+03 | 0.00 | 48,298.2 / 190.15 | 0.04 |

- 予測どおり、latent側の値域は ∝ 1/scale で拡大し、500 iterで幾何文脈の約40倍、1K iter以降は幾何文脈の全値域が入力int8ステップの1段未満になった（stage 1〜3の入力でも融合入力でも幾何文脈は0へ丸められる）。floatがscaleを回復し始める2K〜2.5K iterでも値域は縮まず、2.5Kで±2.8×10⁵まで拡大した。
- 解釈：observerの値域は微分不可能なので、「scaleを上げればlatent側の値域が縮み、幾何文脈の分解能が戻る」という利得は勾配に現れない。latent経路がノイズで役に立たない間はlatent自身のレート項だけがscaleを下げ続ける。（**2026-11-03訂正**：後半は誤り。scaleは2.5K前後で底を打ち、崩壊状態のまま上がり続ける。崩壊は吸収状態ではなく、回復することがある。下の「`seed1`の結果と一時崩壊」を参照）
- 3K時点の実bitstreamでlatentチャネル1〜3が各37,944 Bと同一なのは、3チャネルのentropy段の入力がほぼ同じ値へ潰れて同じ分布を予測しているためと考えられる（30Kの最終モデルでは全チャネル36 B）。

## 結論（qat5k完了時点、2026-11-02 21:15）

- **判定：H1を支持**（事前基準どおり）。`qat5k`は崩壊せず（latent 130,200 B＝全体の9.50% ≥ 0.5%）、同PSNR換算でfloat比0.866（≤ 1.05）。
- 生の値：`qat5k` 30.990 dB / 1,370,704 B、float 30.902 dB / 1,351,557 B（サイズ +1.4%、PSNR +0.088 dB）。テスト29視点での対応差は +0.088 ± 0.053 dB（標準誤差、16/29視点で正）で、視点間のばらつきの範囲内。換算値0.866は、傾き1.79/dBがこのPSNR差を増幅した値であり、「floatより13%小さい」とは主張しない。**QATの開始をfloatのlatent回復後（5K）へ遅らせたint版は、float版と同等のRD**と記録する。単一seed・単一点の結果。
- 公式int版（E001）比：サイズ −12.6%、PSNR +0.083 ± 0.040 dB（18/29視点で正）。**同等以上の画質で12.6%小さい**。特徴streamは740,819 B → 429,600 B（float 390,054 B）。
- 機構：観測runでH1′の予測（latent側値域 ∝ 1/scale、幾何文脈の量子化段数が1未満へ）を確認した。`qat5k`ではfake-quant開始時（5K）にlatent coding scaleが0.56まで回復しており、値域の爆発が起きない。
- 含意：このシーン・レートでは、COSA-GSのビット一致（int8 QAT）のRDコストは、崩壊を避ければほぼ0。公式int版のRDは崩壊で過小評価されている可能性があり、ベースライン比較では崩壊の有無を必ず記録する。崩壊の頻度（シーン・レート・seed依存）と、学習スケジュールに依存しない対策は[E004](E004_collapse_free_qat.md)で調べる。
- `seed1`の結果は次節。

## 追記：`seed1`の結果と一時崩壊（2026-11-03 00:10）

- **事前規則による記録**：`seed1`（公式int設定・seed 1）は最終的に崩壊しなかった（latent 97,646 B＝全体の6.77% ≥ 0.5%）。事前規則どおり「崩壊は公式設定で毎回起きるわけではない（偶発的にも起きる）」と記録する。
- ただし学習の途中では崩壊していた。latent coding scaleは1K iterで2.3e-5、5Kで1.6e-4（float・`qat5k`は2.5Kで0.24、5Kで0.54〜0.56）。その後もゆっくり上がり（5K→15Kで約33倍、15Kで5.3e-3）、15〜17Kで0.06→0.17へ急に戻って、latent streamが育ち始めた（学習中の予測サイズ 0.009 MB @15K → 0.054 MB @17K → 0.099 MB @30K）。
- 最終checkpointのobserver値域（25Kで凍結）は健全なrunと同じ形になっている：

| run | latent entropy stage 1〜3 入力の値域 / int8 step | 融合入力の最大値 / step | 幾何文脈の段数（stage 1〜3 / 融合） |
|---|---|---|---|
| 公式int seed 0（E001、最終崩壊） | −1146〜1150 / 9.04 | 327 / 1.29 | 3.3 / 23 |
| 公式int seed 1（`seed1`） | −17.5〜30.4 / 0.17〜0.19 | 30.4 / 0.12 | 161〜181 / 253 |
| `qat5k`（崩壊なし） | −16.5〜48.1 / 0.25 | 48.1 / 0.19 | 189 / 253 |

- 遅い回復のコスト：`seed1`は`qat5k`と同じPSNR（29視点の対応差 −0.001 ± 0.064 dB）で5.2%大きい（特徴stream +7.4%）。seed 0（E001）比では8.0%小さい（+0.082 ± 0.079 dB）。
- **H1′の解釈の修正**：上の観測runの解釈（「latent自身のレート項だけがscaleを下げ続ける」、H1の「崩壊が固定される」）は強すぎた。scaleは2.5K前後で底を打ち、崩壊状態のままでも上がり続ける（seed 0でも5K→25Kで約70倍）。崩壊は抜け出しにくい状態であって吸収状態ではなく、observerが値域を追っている間（〜25K）にscaleが十分戻れば回復する。seed 0は25K時点でもscale 4.5e-4（幾何文脈 約3段）で、observerの凍結（25K）で崩壊が確定した。scaleを押し上げている勾配の出どころは特定していない。H1の判定（`qat5k`での事前基準）は変わらない。
- **公式int設定のrunはすべて同じ一時崩壊を経ている**：E001 drjohnson λ=0.004（5Kで2.2e-4、17Kで回復、最終latent 4.16%）、E001 bicycle λ=0.002（学習中、5Kで1.8e-4、12Kで回復）。観測run（3Kまで）を含め、公式int設定の5 runすべてが2.5〜5K時点で崩壊状態にあり、latentが崩壊しなかったint版は`qat5k`だけ。playroomの3 runでは回復が遅いほど`qat5k`比で悪い（16Kで回復：サイズ +5.2%・PSNR同等、回復なし：サイズ +14.4%・PSNR −0.083 ± 0.040 dB）が、3 runだけの観察で、一般化はしない。
- 記述用の定義（2026-11-03、`seed1`を見た後に設定。判定には使わない）：**一時崩壊**＝最終的には崩壊していないが、5K時点のlatent coding scale < 0.01。**回復iter**＝5Kより後でscale ≥ 0.05になった最初の記録iter（500 iterごと）。`gsclab.analysis.baselines.collapse_state`で計算し、E001・E003・E004の表に併記する。
- 既報の有無（2026-11-03確認）：論文はQAT版を「ほとんどのレート点でfloat版に近く、DeepBlending・BungeeNeRFの一部の低レート点で小さな画質損失」と述べるだけで、latentの崩壊には触れていない。公式リポジトリ（HEADは本環境と同じ`d81f98a`）のissue・PRは0件。
- E004への影響：H2の観測条件（1K以降の全記録点で幾何文脈 ≥ 8段）は一時崩壊も捉えるので、事前基準のままでよい。Stage 2では公式int版の各点について、事前規則の最終崩壊に加えて一時崩壊と回復iterも記録する（記述のみ）。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.latent_collapse` が自動生成）

**deep_blending/playroom、λ=0.004**

| run | latent B（全体比） | 崩壊 | 特徴 B | 全体 B | anchors | PSNR | ΔPSNR vs float（29視点の対応差 ± SE） | サイズ比 vs float（生） | 同PSNR換算 | latent coding scale 5K / 30K | 幾何文脈の最少段数（1K以降） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E001 float | 137,390（10.17%） | no | 390,054 | 1,351,557 | 87,777 | 30.902 | — | 1.000 | 1.000 | 0.54 / 1.15 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/aqo0xn1i) |
| E001 int | 144（0.01%） | yes | 740,819 | 1,567,792 | 81,074 | 30.907 | +0.004 ± 0.043 | 1.160 | 1.151 | 6.4e-06 / 0.02 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/02tcewdz) |
| E003 int_lmb0.004_qat5k | 130,200（9.50%） | no | 429,600 | 1,370,704 | 86,968 | 30.990 | +0.088 ± 0.053 | 1.014 | 0.866 | 0.56 / 0.83 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l38239ws) |
| E003 int_lmb0.004_seed1 | 97,646（6.77%） | no（一時：16Kで回復） | 461,339 | 1,441,760 | 94,464 | 30.989 | +0.087 ± 0.077 | 1.067 | 0.913 | 0.00016 / 0.41 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i85sfyvf) |

同PSNR換算の傾き k = d ln(サイズ)/d PSNR = 1.79 /dB（論文float曲線、PCHIP、float runのPSNRで評価）

<!-- results:end -->
