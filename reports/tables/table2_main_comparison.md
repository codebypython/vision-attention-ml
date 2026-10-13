# Table 2: Main 3-Model Comparison (Mean +/- Std over Seeds 42, 123, 2026)

| Model | Params (M) | FLOPs (G) | .pth (MB) | GPU (ms) | CPU (ms) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched Acc (%) | Enriched F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 2.232 | 0.326 | 8.74 | 8.27 | 30.23 | 99.17 +/- 0.28 | 99.16 +/- 0.28 | 86.51 +/- 2.40 | 86.33 +/- 2.42 |
| CBAM-MobileNetV2 (Reference) | 2.261 | 0.327 | 8.87 | 17.99 | 40.13 | 98.70 +/- 1.31 | 98.71 +/- 1.31 | 83.65 +/- 4.05 | 83.45 +/- 4.14 |
| CA-MS-MobileNetV2 (Proposed) | 2.612 | 0.338 | 10.25 | 18.19 | 46.31 | 98.98 +/- 0.58 | 98.98 +/- 0.58 | 83.33 +/- 1.65 | 83.00 +/- 1.75 |

## Per-Class F1 Breakdown (% Mean +/- Std)

| Model | Split | Crazing | Inclusion | Patches | Pitted Surface | Rolled In Scale | Scratches |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | NEU_Clean | 100.00 +/- 0.00 | 97.77 +/- 1.00 | 100.00 +/- 0.00 | 99.44 +/- 0.48 | 99.18 +/- 0.82 | 98.60 +/- 0.49 |
| MobileNetV2 (Baseline) | Enriched | 89.89 +/- 1.83 | 94.03 +/- 3.25 | 85.84 +/- 1.27 | 75.01 +/- 5.52 | 97.17 +/- 1.41 | 76.02 +/- 7.37 |
| CBAM-MobileNetV2 (Reference) | NEU_Clean | 99.44 +/- 0.49 | 98.31 +/- 1.48 | 98.63 +/- 1.71 | 98.08 +/- 2.63 | 99.72 +/- 0.48 | 98.04 +/- 1.30 |
| CBAM-MobileNetV2 (Reference) | Enriched | 90.33 +/- 6.07 | 96.65 +/- 0.86 | 76.54 +/- 4.02 | 74.60 +/- 6.56 | 96.31 +/- 2.10 | 66.25 +/- 6.91 |
| CA-MS-MobileNetV2 (Proposed) | NEU_Clean | 100.00 +/- 0.00 | 97.76 +/- 0.50 | 100.00 +/- 0.00 | 98.03 +/- 1.76 | 99.45 +/- 0.95 | 98.63 +/- 1.25 |
| CA-MS-MobileNetV2 (Proposed) | Enriched | 89.35 +/- 5.87 | 92.79 +/- 3.92 | 80.53 +/- 2.58 | 71.48 +/- 3.73 | 93.93 +/- 1.71 | 69.90 +/- 1.44 |
