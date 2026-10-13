# Table 4: Conveyor Stress Test Robustness (Macro-F1 % Mean +/- Std, Seeds 42, 123, 2026)

| Model | NEU_Clean F1 (%) | Blur 7px F1 (%) | Blur 11px F1 (%) | Blur Combined F1 (%) | Glare F1 (%) | Delta_Blur (pp / rel%) | Delta_Glare (pp / rel%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 99.16 +/- 0.28 | 61.78 +/- 2.76 | 45.89 +/- 5.14 | 54.22 +/- 3.47 | 96.30 +/- 2.87 | -44.95 pp (-45.33%) | -2.87 pp (-2.90%) |
| CBAM-MobileNetV2 (Reference) | 98.71 +/- 1.31 | 68.17 +/- 3.92 | 51.72 +/- 6.57 | 60.26 +/- 5.01 | 96.20 +/- 1.68 | -38.45 pp (-38.91%) | -2.51 pp (-2.54%) |
| CA-MS-MobileNetV2 (Proposed) | 98.98 +/- 0.58 | 71.45 +/- 4.69 | 55.16 +/- 9.61 | 63.72 +/- 4.48 | 98.06 +/- 0.48 | -35.26 pp (-35.61%) | -0.92 pp (-0.93%) |
