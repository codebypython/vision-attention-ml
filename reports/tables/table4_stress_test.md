# Table 4: Conveyor Stress Test Robustness (Macro-F1 % Mean +/- Std, Seeds 42, 123, 2026)

| Model | NEU_Clean F1 (%) | Blur 7px F1 (%) | Blur 11px F1 (%) | Blur Combined F1 (%) | Glare F1 (%) | Delta_Blur (pp / rel%) | Delta_Glare (pp / rel%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 98.44 +/- 1.50 | 65.64 +/- 7.50 | 50.51 +/- 9.92 | 58.44 +/- 8.29 | 97.60 +/- 1.27 | -40.01 pp (-40.71%) | -0.84 pp (-0.86%) |
| CBAM-MobileNetV2 (Reference) | 98.79 +/- 0.65 | 71.13 +/- 9.38 | 52.59 +/- 12.60 | 62.16 +/- 10.68 | 95.58 +/- 2.71 | -36.63 pp (-37.07%) | -3.21 pp (-3.24%) |
| CA-MS-MobileNetV2 (Proposed) | 99.45 +/- 0.28 | 70.20 +/- 3.58 | 53.37 +/- 1.97 | 62.01 +/- 1.18 | 98.52 +/- 0.70 | -37.44 pp (-37.65%) | -0.93 pp (-0.93%) |

## Progressive Motion Blur Degradation (Macro-F1 % Mean +/- Std)

| Model | Length 0px | Length 3px | Length 5px | Length 7px | Length 9px | Length 11px | Length 15px |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 98.44 +/- 1.50 | 97.80 +/- 2.64 | 82.71 +/- 13.91 | 65.64 +/- 7.50 | 57.60 +/- 8.20 | 50.51 +/- 9.92 | 40.94 +/- 11.82 |
| CBAM-MobileNetV2 (Reference) | 98.79 +/- 0.65 | 98.89 +/- 0.28 | 90.71 +/- 2.95 | 71.13 +/- 9.38 | 60.38 +/- 11.66 | 52.59 +/- 12.60 | 39.12 +/- 12.86 |
| CA-MS-MobileNetV2 (Proposed) | 99.45 +/- 0.28 | 98.89 +/- 0.48 | 83.73 +/- 10.20 | 70.20 +/- 3.58 | 61.43 +/- 1.70 | 53.38 +/- 1.97 | 40.37 +/- 8.98 |

## Progressive Specular Glare Degradation (Macro-F1 % Mean +/- Std)

| Model | Amplitude 0.00 | Amplitude 0.20 | Amplitude 0.35 | Amplitude 0.50 |
| :--- | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 98.44 +/- 1.50 | 98.07 +/- 1.19 | 97.60 +/- 1.27 | 95.84 +/- 2.00 |
| CBAM-MobileNetV2 (Reference) | 98.79 +/- 0.65 | 98.52 +/- 0.89 | 95.58 +/- 2.71 | 89.02 +/- 5.47 |
| CA-MS-MobileNetV2 (Proposed) | 99.45 +/- 0.28 | 98.80 +/- 0.16 | 98.43 +/- 0.70 | 96.48 +/- 2.53 |
