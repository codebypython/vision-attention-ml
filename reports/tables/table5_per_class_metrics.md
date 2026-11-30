# Table 5: Per-Class Precision, Recall, F1-Score, and Support (Mean +/- Std over Seeds 42, 123, 2026)

## Test_NEU_Clean

| Model | Defect Class | Support | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | Crazing | 60 | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 100.00 +/- 0.00 |
| MobileNetV2 (Baseline) | Inclusion | 60 | 93.35 +/- 8.83 | 98.33 +/- 1.67 | 95.58 +/- 4.06 |
| MobileNetV2 (Baseline) | Patches | 60 | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 100.00 +/- 0.00 |
| MobileNetV2 (Baseline) | Pitted Surface | 60 | 98.91 +/- 0.95 | 95.56 +/- 7.70 | 97.07 +/- 3.65 |
| MobileNetV2 (Baseline) | Rolled In Scale | 60 | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 100.00 +/- 0.00 |
| MobileNetV2 (Baseline) | Scratches | 60 | 99.45 +/- 0.95 | 96.67 +/- 3.33 | 98.01 +/- 1.34 |
| CBAM-MobileNetV2 (Reference) | Crazing | 60 | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 100.00 +/- 0.00 |
| CBAM-MobileNetV2 (Reference) | Inclusion | 60 | 97.77 +/- 0.91 | 96.67 +/- 2.89 | 97.19 +/- 1.33 |
| CBAM-MobileNetV2 (Reference) | Patches | 60 | 99.45 +/- 0.95 | 100.00 +/- 0.00 | 99.72 +/- 0.48 |
| CBAM-MobileNetV2 (Reference) | Pitted Surface | 60 | 98.32 +/- 1.67 | 96.67 +/- 0.00 | 97.48 +/- 0.82 |
| CBAM-MobileNetV2 (Reference) | Rolled In Scale | 60 | 98.41 +/- 2.75 | 100.00 +/- 0.00 | 99.19 +/- 1.41 |
| CBAM-MobileNetV2 (Reference) | Scratches | 60 | 98.90 +/- 0.95 | 99.44 +/- 0.96 | 99.17 +/- 0.83 |
| CA-MS-MobileNetV2 (Proposed) | Crazing | 60 | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 100.00 +/- 0.00 |
| CA-MS-MobileNetV2 (Proposed) | Inclusion | 60 | 97.86 +/- 2.42 | 99.44 +/- 0.96 | 98.63 +/- 1.25 |
| CA-MS-MobileNetV2 (Proposed) | Patches | 60 | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 100.00 +/- 0.00 |
| CA-MS-MobileNetV2 (Proposed) | Pitted Surface | 60 | 98.91 +/- 0.95 | 98.89 +/- 1.92 | 98.88 +/- 0.50 |
| CA-MS-MobileNetV2 (Proposed) | Rolled In Scale | 60 | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 100.00 +/- 0.00 |
| CA-MS-MobileNetV2 (Proposed) | Scratches | 60 | 100.00 +/- 0.00 | 98.33 +/- 0.00 | 99.16 +/- 0.00 |

## Test_Enriched

| Model | Defect Class | Support | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | Crazing | 35 | 87.85 +/- 4.41 | 94.29 +/- 2.86 | 90.86 +/- 1.20 |
| MobileNetV2 (Baseline) | Inclusion | 35 | 96.29 +/- 1.47 | 98.10 +/- 1.65 | 97.17 +/- 0.05 |
| MobileNetV2 (Baseline) | Patches | 35 | 86.87 +/- 6.97 | 80.95 +/- 7.19 | 83.73 +/- 6.45 |
| MobileNetV2 (Baseline) | Pitted Surface | 35 | 83.52 +/- 0.78 | 77.14 +/- 5.71 | 80.13 +/- 2.99 |
| MobileNetV2 (Baseline) | Rolled In Scale | 35 | 94.49 +/- 2.63 | 97.14 +/- 0.00 | 95.79 +/- 1.35 |
| MobileNetV2 (Baseline) | Scratches | 35 | 76.62 +/- 1.69 | 78.10 +/- 4.36 | 77.32 +/- 2.82 |
| CBAM-MobileNetV2 (Reference) | Crazing | 35 | 89.21 +/- 4.47 | 91.43 +/- 7.56 | 90.07 +/- 2.74 |
| CBAM-MobileNetV2 (Reference) | Inclusion | 35 | 97.14 +/- 2.86 | 93.33 +/- 4.36 | 95.12 +/- 1.76 |
| CBAM-MobileNetV2 (Reference) | Patches | 35 | 84.90 +/- 2.27 | 80.00 +/- 5.71 | 82.29 +/- 3.07 |
| CBAM-MobileNetV2 (Reference) | Pitted Surface | 35 | 72.67 +/- 8.44 | 76.19 +/- 8.25 | 73.80 +/- 1.73 |
| CBAM-MobileNetV2 (Reference) | Rolled In Scale | 35 | 95.49 +/- 2.93 | 99.05 +/- 1.65 | 97.21 +/- 1.35 |
| CBAM-MobileNetV2 (Reference) | Scratches | 35 | 70.39 +/- 3.47 | 67.62 +/- 4.36 | 68.91 +/- 3.11 |
| CA-MS-MobileNetV2 (Proposed) | Crazing | 35 | 92.76 +/- 5.32 | 95.24 +/- 1.65 | 93.95 +/- 3.38 |
| CA-MS-MobileNetV2 (Proposed) | Inclusion | 35 | 100.00 +/- 0.00 | 95.24 +/- 1.65 | 97.56 +/- 0.86 |
| CA-MS-MobileNetV2 (Proposed) | Patches | 35 | 85.86 +/- 4.37 | 80.95 +/- 8.25 | 83.22 +/- 5.76 |
| CA-MS-MobileNetV2 (Proposed) | Pitted Surface | 35 | 82.01 +/- 4.46 | 80.95 +/- 7.19 | 81.27 +/- 3.22 |
| CA-MS-MobileNetV2 (Proposed) | Rolled In Scale | 35 | 93.76 +/- 1.44 | 100.00 +/- 0.00 | 96.78 +/- 0.77 |
| CA-MS-MobileNetV2 (Proposed) | Scratches | 35 | 73.36 +/- 9.99 | 74.29 +/- 5.71 | 73.73 +/- 7.51 |

## Test_Blur

| Model | Defect Class | Support | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | Crazing | 120 | 33.33 +/- 57.74 | 0.28 +/- 0.48 | 0.55 +/- 0.95 |
| MobileNetV2 (Baseline) | Inclusion | 120 | 56.10 +/- 20.13 | 98.33 +/- 1.67 | 69.96 +/- 15.08 |
| MobileNetV2 (Baseline) | Patches | 120 | 97.92 +/- 3.61 | 49.72 +/- 12.51 | 65.47 +/- 11.68 |
| MobileNetV2 (Baseline) | Pitted Surface | 120 | 57.12 +/- 13.06 | 58.89 +/- 34.06 | 51.94 +/- 16.75 |
| MobileNetV2 (Baseline) | Rolled In Scale | 120 | 58.42 +/- 17.85 | 83.89 +/- 7.74 | 67.67 +/- 11.13 |
| MobileNetV2 (Baseline) | Scratches | 120 | 99.43 +/- 0.99 | 91.11 +/- 4.59 | 95.03 +/- 2.10 |
| CBAM-MobileNetV2 (Reference) | Crazing | 120 | 66.67 +/- 57.74 | 5.28 +/- 7.74 | 9.37 +/- 13.48 |
| CBAM-MobileNetV2 (Reference) | Inclusion | 120 | 58.61 +/- 8.09 | 98.89 +/- 0.48 | 73.37 +/- 6.49 |
| CBAM-MobileNetV2 (Reference) | Patches | 120 | 99.15 +/- 1.48 | 63.06 +/- 34.38 | 72.97 +/- 27.84 |
| CBAM-MobileNetV2 (Reference) | Pitted Surface | 120 | 59.56 +/- 20.07 | 63.06 +/- 7.09 | 60.51 +/- 14.11 |
| CBAM-MobileNetV2 (Reference) | Rolled In Scale | 120 | 55.32 +/- 1.10 | 82.22 +/- 18.19 | 65.61 +/- 6.35 |
| CBAM-MobileNetV2 (Reference) | Scratches | 120 | 92.52 +/- 4.74 | 90.00 +/- 3.00 | 91.16 +/- 2.15 |
| CA-MS-MobileNetV2 (Proposed) | Crazing | 120 | 33.33 +/- 57.74 | 0.83 +/- 1.44 | 1.63 +/- 2.82 |
| CA-MS-MobileNetV2 (Proposed) | Inclusion | 120 | 57.31 +/- 6.92 | 100.00 +/- 0.00 | 72.70 +/- 5.47 |
| CA-MS-MobileNetV2 (Proposed) | Patches | 120 | 100.00 +/- 0.00 | 56.11 +/- 18.75 | 70.57 +/- 16.48 |
| CA-MS-MobileNetV2 (Proposed) | Pitted Surface | 120 | 64.49 +/- 17.68 | 70.83 +/- 9.61 | 65.68 +/- 7.50 |
| CA-MS-MobileNetV2 (Proposed) | Rolled In Scale | 120 | 54.54 +/- 12.51 | 83.06 +/- 8.83 | 65.67 +/- 11.67 |
| CA-MS-MobileNetV2 (Proposed) | Scratches | 120 | 99.71 +/- 0.50 | 92.22 +/- 2.55 | 95.80 +/- 1.15 |
