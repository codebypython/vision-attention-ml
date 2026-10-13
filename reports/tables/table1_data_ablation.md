# Table 1: Data Enrichment and 3-Channel Feature Fusion Ablation (MobileNetV2, Seed 42)

| Configuration | Input Mode | Train Samples | Val F1 (%) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched Acc (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Config A: NEU Raw (Gray 3ch) | gray_3ch | 1,224 | 78.39 | 96.39 | 96.39 | 40.48 | 35.11 | 52.92 | 95.31 |
| Config B: NEU + Reflect-101 Aug (Gray 3ch) | gray_3ch | 4,500 | 73.55 | 99.17 | 99.17 | 30.48 | 26.64 | 60.10 | 98.61 |
| Config C: NEU + Severstal + X-SDD + Aug (Gray 3ch) | gray_3ch | 6,600 | 96.49 | 100.00 | 100.00 | 87.14 | 87.06 | 48.61 | 98.88 |
| Config D: Config C + 3-Ch Fusion (Gray+CLAHE+Sobel) | fusion_3ch | 6,600 | 96.80 | 99.17 | 99.17 | 84.29 | 84.18 | 50.23 | 97.20 |
