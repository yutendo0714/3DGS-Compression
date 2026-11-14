# E019：Orbit Phase 2 — 整数版（F2の上）でのOrbit-T

- 作成：2026-11-14 07:55（目的・仮説・判定基準は結果を見る前に固定） / 状態：事前登録
- W&B：group `E019`
- 位置付け：[E013](E013_orbit_g3.md)でH13・H13-Qがともに成立し、事前規則どおりPhase 2（int版への移植）へ進む。
  - E013の規則：「土台は崩壊の無いQATのF2（E004）、2シーン×3レート、復号シンボルのビット一致検査」。
  - COSA-GSの整数版は、機種をまたいでビット一致で復号できる、論文の主な形。float版での得が、量子化を模した学習（QAT）と整数の確率モデルの上でも残るかを確かめる。

## 方法

- 実装：[`gsclab.models.cosa_orbit_int`](../../src/gsclab/models/cosa_orbit_int.py)（variant `orbit_int`）。2026-11-10に実装・テスト・試運転済み（[2026-11-10_orbit_mechanism.md](../research_log/2026-11-10_orbit_mechanism.md)の§1）。
  - 学習：Orbit-T（学習する回転Qとチャネル別ステップ）を、公式の整数版のQATと、E004のF2（`latent_context_rounding`）の上で行う。
  - 圧縮：回転とステップを公式の整数版の容器に畳み込む。特徴の確率モデルの最後の層は、平均を出す行の重み・biasと、そのint8の重みのスケールをs/s₀倍する（int8の重みは畳み込む前と同じ）。追加の伝送はなく、公式の整数版の復号器がそのまま使える。
- 新しいハイパーパラメータはない。設定はE004のF2とE013のO3を合わせたもの。

### 系

| 記号 | 設定 | run |
|---|---|---|
| F2 | `--variant xint`、`model.latent_context_rounding=true model.observer_log_every=100`（E004と同じ） | playroom：E004のseed 0（3λ）とseed 1（λ=0.004）を使い、seed 1のλ=0.001・0.016を**新規**。room：**新規**6 run |
| OI | `--variant orbit_int`、F2の設定＋`model.orbit_rotation=true model.orbit_channel_steps=true` | **新規**：2シーン×3λ×2 seed |

- シーンとλ：
  - deep_blending/playroom：λ = 0.001、0.004、0.016（H12のシーン）
  - mipnerf360/room：λ = 0.0006、0.002、0.008（E013で、回転の寄与がはっきり出たシーン）
- seed：0と1。新規は計20 run（playroom 8、room 12）。
- `observer_log_every`は記録だけで、学習を変えない（E004と同じにそろえる）。
- 投入：2本のキュー（tmux `e019a`＝playroom、`e019b`＝room）。3本目の枠は、Phase C（公式int版のベースライン、tmux `chain`）が使い続ける。

## 評価と判定基準（事前固定）

- 評価はE012・E013と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS（整数の復号器で復号したモデル）
  - シーンごとに、seedの平均で作った3点曲線どうしのBD-rate（PCHIP、共通区間）
  - seedのブートストラップ（セルごとにseedを復元抽出、2000回、乱数seed 0）の5〜95パーセンタイル
- **H19（Orbit-Tの得は整数版でも残る）**：OI vs F2について、**2シーンとも**次の3つをすべて満たす。
  - PSNRのBD-rateが−5%以下
  - そのブートストラップの95パーセンタイルが0未満
  - SSIMとLPIPSのBD-rateがともに0以下
- H19は、2シーンの24 run（新規20＋E004の4）が揃った時点で判定する。
- 外れ値は除外しない。

判定：

- H19成立 → Orbit-Tは整数版でも効く。Phase 3（全シーンでの評価、整数版）を別のノートで設計する。
- H19不成立だが、2シーンとも3指標のBD-rateがすべて0以下 → 「整数版では小さい改善」と記録する。QATとの相互作用（観測器、畳み込み、latentの崩れ）を、streamの記述から調べる。
- それ以外 → 「整数版への移植で得が失われる」と記録し、原因を調べる。

記述（判定に使わない）：

- OI vs 公式int（E001のseed 0）、F2 vs 公式int。
- streamの割合、生きたlatentのチャネルの数（streamが2,000 B以上）。
- 復号の確認：
  - `gsclab.analysis.decode_check`：学習した値と復号した値が、全属性で半ステップ以内か。
  - ビット一致：`scene.bin`を別のプロセスで復号し直し、学習の最後の復号（`point_cloud/decoded.ply`、`decoded_mask.pt`）とビット単位で同じか。道具は、runの間に用意する。
- Orbit-Tの仕組みの記述（[`gsclab.probes.orbit_basis`](../../src/gsclab/probes/orbit_basis.py)）：残差のエネルギーの集中、ステップの幅。floatのO3と比べる。

## 結果

<!-- results:start -->
<!-- results:end -->
