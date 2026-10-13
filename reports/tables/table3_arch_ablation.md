# Table 3: Architectural Component and Stage Placement Ablation (Seed 42)

| Architecture Variant | Params (M) | FLOPs (G) | GPU (ms) | CPU (ms) | NEU_Clean Acc (%) | NEU_Clean F1 (%) | Enriched Acc (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 2.232 | 0.326 | 8.12 | 30.00 | 99.17 | 99.17 | 84.29 | 84.18 | 50.23 | 97.20 |
| + MS-DW Only (Stage 4-6) | 2.275 | 0.332 | 10.55 | 36.37 | 98.89 | 98.89 | 86.67 | 86.37 | 62.07 | 98.05 |
| + Coordinate Attention Only (Stage 4-6) | 2.569 | 0.332 | 16.09 | 40.26 | 99.44 | 99.44 | 85.71 | 85.47 | 58.07 | 98.33 |
| CA-MS-MobileNetV2 (Stage 7) | 2.328 | 0.328 | 8.84 | 40.81 | 97.78 | 97.78 | 85.24 | 84.97 | 63.16 | 97.23 |
| CA-MS-MobileNetV2 (Stage 2-7) | 2.734 | 0.351 | 25.36 | 73.13 | 99.72 | 99.72 | 88.57 | 88.47 | 54.20 | 98.60 |
| CA-MS-MobileNetV2 (Proposed, Stage 4-6) | 2.612 | 0.338 | 17.50 | 45.44 | 98.33 | 98.33 | 81.43 | 80.98 | 68.83 | 97.78 |
