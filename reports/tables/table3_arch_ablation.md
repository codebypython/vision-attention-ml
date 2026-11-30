# Table 3: Architectural Component and Stage Placement Ablation (Seed 42)

| Architecture Variant | Params (M) | FLOPs (G) | GPU (ms) | CPU (ms) | Val F1 (%) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 2.232 | 0.326 | 13.64 | 42.32 | 97.95 | 99.17 | 99.17 | 90.05 | 58.47 | 98.34 |
| + MS-DW Only (Stage 4-6) | 2.275 | 0.332 | 11.78 | 37.79 | 96.80 | 98.61 | 98.61 | 85.97 | 48.60 | 97.78 |
| + Coordinate Attention Only (Stage 4-6) | 2.569 | 0.332 | 19.00 | 43.40 | 96.80 | 99.17 | 99.16 | 84.51 | 66.51 | 95.03 |
| CA-MS-MobileNetV2 (Stage 7) | 2.328 | 0.328 | 10.73 | 33.81 | 97.08 | 98.89 | 98.89 | 87.01 | 57.07 | 97.23 |
| CA-MS-MobileNetV2 (Stage 2-7) | 2.734 | 0.351 | 28.56 | 72.15 | 97.95 | 99.44 | 99.44 | 89.02 | 51.25 | 97.24 |
| CA-MS-MobileNetV2 (Proposed, Stage 4-6) | 2.612 | 0.338 | 24.43 | 59.77 | 97.08 | 99.17 | 99.17 | 85.09 | 63.16 | 97.77 |
