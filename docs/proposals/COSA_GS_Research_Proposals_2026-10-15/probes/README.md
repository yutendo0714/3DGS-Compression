# 小規模診断スクリプト

NumPyとPython 3.10以上を使用。`COSA-GS`本体・GPUなしでも動作。

```bash
python probes/sanity_probes.py all
python -m unittest discover -s tests -v
```

### 検証できるもの

- **Orbit**：直交GaugeとRenderer第一層の重みFoldにより、**量子化前のLinear値**が数値誤差内で一致すること。量子化後は一般に差が残ること。
- **ReCo**：`n uses×(saving per use−assignment cost) > dictionary bytes`という簡易MDL損益分岐。適応的コード選択の動作テスト。実Bitstreamではない。
- **Set**：Pointwise decoderのPermutation equivarianceと、旧slot-specific headをOffsetだけ並べ替えると結果が変わること。

### COSA Dumpの診断

```python
import numpy as np
np.savez("scene_probe.npz", anchor_feat=feat, feat_mean=pred_mean,
         offset=offset, offset_mean=pred_offset_mean)
```

```bash
python probes/sanity_probes.py audit --npz scene_probe.npz
```

出力する`idealized_gaussian_TC_bits_per_vector`は、**連続Gaussian独立モデルに関する参考指標**です。Quantizer, mean prediction, mask, context, actual coder, headerの効果を含みません。真の符号長改善の主張には使えません。Offsetのinactive slotが未初期化値を含む場合は**active offsetだけ**を正しく取り扱う追加処理が必要です。現Auditはinactive maskを処理しないので、MaskがあるシーンではOffset統計は参考以下です。

### 次に実装すべき拡張

1. Anchor FeatureのGaussian predicted scaleを使った**離散Gaussian PMF**を正確に計算し、COSA rANS coderでTensorを実符号化する。
2. FeatureやOffsetの保存が`npz` dumpsであるときも、Rateは**`len(scene.bin)`**と同義でないことを明示する。
3. `Prototype code bytes / Mode bytes / Residual bytes`を実bitstream lengthで検証する。
4. 旧COSA Rendererの3つのFirst Linear層のFP16 FoldでRender出力がどう変わるか測定する。
