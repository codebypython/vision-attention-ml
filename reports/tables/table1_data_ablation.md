# Table 1: Data Enrichment and 3-Channel Feature Fusion Ablation (MobileNetV2, Mean +/- Std over Seeds 42, 123, 2026)

| Configuration | Input Mode | Train Samples | Val F1 (%) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched Acc (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Config A: NEU Raw (Gray 3ch) | gray_3ch | 1,224 | 75.87 +/- 0.68 | 98.98 +/- 0.70 | 98.98 +/- 0.70 | 30.79 +/- 0.73 | 26.42 +/- 1.39 | 61.42 +/- 2.13 | 97.88 +/- 1.65 |
| Config B: NEU + Reflect-101 Aug (Gray 3ch) | gray_3ch | 4,500 | 74.06 +/- 0.28 | 99.72 +/- 0.28 | 99.72 +/- 0.28 | 33.33 +/- 2.47 | 29.00 +/- 2.17 | 51.32 +/- 7.23 | 99.16 +/- 0.56 |
| Config C: NEU + Severstal + X-SDD + Aug (Gray 3ch) | gray_3ch | 6,600 | 97.57 +/- 0.45 | 99.72 +/- 0.28 | 99.72 +/- 0.28 | 86.67 +/- 1.90 | 86.45 +/- 2.03 | 54.03 +/- 6.80 | 98.52 +/- 0.64 |
| Config D: Config C + 3-Ch Fusion (Gray+CLAHE+Sobel) | fusion_3ch | 6,600 | 97.27 +/- 0.61 | 98.43 +/- 1.53 | 98.44 +/- 1.50 | 87.62 +/- 2.08 | 87.50 +/- 2.23 | 58.44 +/- 8.29 | 97.60 +/- 1.27 |
