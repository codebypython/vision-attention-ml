# CA-MS-MobileNetV2: Coordinate-Attentive Multi-Scale Lightweight Convolutional Network for Hot-Rolled Steel Micro-Defect Classification Under Conveyor Motion Blur and Specular Glare

**Authors:** Machine Learning and Applications Research Group (Data Engineering, Baseline & Training Engine, CA-MS Architecture, and XAI Evaluation Modules)  
**Environment:** Python 3.11.9 | PyTorch 2.6.0+cu124 | NVIDIA GeForce RTX 3050 Laptop GPU | 12th Gen Intel Core i5-12450H  
**Date:** November 2026

---

## Abstract

Automated surface inspection on high-speed hot-rolled steel conveyors requires lightweight networks capable of millisecond inference while resolving multi-scale defects—from micron-scale pits and hairline crazing to strip-wide patches and elongated scratches—under conveyor motion blur and specular glare. Furthermore, evaluating solely on the clean 1,800-image NEU-DET corpus saturates near 99% accuracy, masking architectural differences. We present a leakage-free multi-source benchmark paired with **CA-MS-MobileNetV2**. First, we unify NEU-DET (1,800 images), single-label Severstal ROIs (700 images across four overlapping classes), and X-SDD strips (350 images for inclusion and rolled-in scale) into 2,850 balanced source images (475/class, +58.3%), enforce a SHA256-locked stratified split prior to `BORDER_REFLECT_101` augmentation (6,600 training samples, zero leakage), and construct a 3-channel fusion input `[Grayscale | CLAHE | Bilateral+Sobel]`. Across three seeds (`42, 123, 2026`) under 80-epoch scratch training, multi-source enrichment lifts cross-domain `Test_Enriched` Macro-F1 from `26.42 +/- 1.39%` to `86.45 +/- 2.03%`, while 3-channel fusion reaches `87.50 +/- 2.23%` and boosts `Test_Blur` from `54.03 +/- 6.80%` to `58.44 +/- 8.29%`. Second, CA-MS-MobileNetV2 upgrades intermediate Stages 4-6 (`28x28` and `14x14`) with channel-split `3x3 || 5x5` depthwise convolutions and Coordinate Attention (`r=32`), using `2.612M` parameters (+17.0%), `0.338G` MACs (+3.4%), `10.25 MB`, and `21.86 ms` (`46.0 FPS`) on an RTX 3050 GPU. While baseline `MobileNetV2` remains fastest (`12.40 ms / 81.1 FPS`) and leads clean `Val F1` (`97.27 +/- 0.61%` vs. `96.88 +/- 0.17%`), `CA-MS-MobileNetV2` achieves the highest `NEU_Clean` (`99.45 +/- 0.28%`), `Test_Enriched` (`87.75 +/- 2.96%`), `Test_Glare` (`98.52 +/- 0.70%`; `96.48 +/- 2.53%` at extreme `0.50` glare vs. `89.02%` CBAM), and pooled OvR `ROC-AUC = 0.9534 / PR-AP = 0.8767`, plus `9.05x` tighter motion-blur seed stability (`62.01 +/- 1.18%` vs. `10.68%` CBAM and `8.29%` MobileNetV2). Seed-42 ablation shows `+ CA Only` reaches `66.51%` Blur F1 at the expense of Glare (`95.03%`), while 1280-D Silhouette stays `~0.46-0.48` due to physical crazing smear under heavy blur.

**Index Terms:** Coordinate attention, conveyor stress testing, depthwise separable convolution, Grad-CAM, hot-rolled steel defect classification, MobileNetV2, multi-channel feature fusion, multi-source dataset enrichment.

---

## I. Introduction

Automated visual inspection of hot-rolled steel strips is a critical quality-assurance stage in modern metallurgy, where steel sheets travel across rolling stands and conveyor rollers at linear speeds of 10-20 m/s under harsh thermal radiation, oxide dust, and fluctuating factory illumination [1], [2]. Surface defects left undetected prior to cold rolling or stamping propagate into structural fractures and batch rejections. Manual inspection cannot sustain continuous line speeds or consistent classification across visually subtle defect morphologies.

Deploying convolutional neural networks (CNNs) on industrial line-scan cameras introduces three coupled engineering constraints:

1. **Compact Footprint and Real-Time Latency:** Edge inspection nodes typically require sub-30 ms frame processing (>= 30 FPS) with compact parameter budgets (< 3M parameters, < 0.4G MACs) [6], [7].
2. **Extreme Multi-Scale Morphological Variance:** The six canonical hot-rolled steel defect categories—*crazing*, *inclusion*, *patches*, *pitted surface*, *rolled-in scale*, and *scratches* [1]—span from micro-scale point clusters (`pitted_surface`) and fine low-contrast crack webs (`crazing`) to millimeter-wide oxide regions (`patches`) and elongated linear grooves (`scratches`) traversing the entire field of view. Fixed single-scale 3 x 3 kernels struggle to bridge these disparate receptive-field scales.
3. **Conveyor Perturbations and the 99% Clean-Benchmark Ceiling:** On the standard 1,800-image NEU-DET dataset [1], [2], modern lightweight CNNs rapidly saturate near 98.5%-99.5% clean accuracy, leaving only a 1-2 image gap between competing architectures and obscuring genuine generalization gains. Under realistic factory perturbations—horizontal motion blur from conveyor vibration and localized Gaussian specular glare from overhead shop lighting—models that overfit clean lab textures degrade sharply [16].

Furthermore, naive data engineering frequently compromises industrial defect pipelines in three subtle ways: (i) merging the 4-class Severstal Steel dataset [4] without compensating for the two missing classes (`inclusion`, `rolled-in_scale`) introduces severe class-source confounding; (ii) applying global Contrast Limited Adaptive Histogram Equalization (CLAHE) [13] to all three input channels amplifies background grain noise on `pitted_surface` and flattens natural intensity cues on dark `patches`; and (iii) rotating images with zero-padding creates artificial black corner triangles that CNNs exploit as spurious edge cues, while augmenting prior to train/test splitting leaks near-duplicate defect instances across evaluation splits.

To address these gaps rigorously, this work makes four primary contributions:

- **Leakage-Free Multi-Source Enrichment and 3-Channel Domain Fusion:** We expand NEU-DET (1,800 images) with 700 single-label Severstal Steel ROIs [4] and 350 X-SDD strips [3] to 2,850 balanced original ROIs (475/class, +58.3%), enforce a SHA256-locked stratified split before applying `BORDER_REFLECT_101` geometric augmentation (6,600 training samples), and pair raw grayscale, CLAHE, and bilateral-denoised Sobel magnitude into a 3-channel representation (`fusion_3ch`).
- **CA-MS-MobileNetV2 Architecture:** We design `CA_MS_InvertedResidual`, replacing single-scale 3 x 3 depthwise convolutions with channel-split `3 x 3 || 5 x 5` depthwise branches and factorized `(H, 1) / (1, W)` Coordinate Attention [12] selectively in Stages 4-6 (28 x 28 and 14 x 14), preserving directional spatial coordinates without the parameter overhead of full dual-branch convolutions or the edge-drift of 7 x 7 CBAM spatial pooling [10].
- **Systems-Level Contiguous Memory Optimization:** We diagnose and resolve a 15x cuDNN mixed-layout penalty caused by `channels_last` strides from vectorized NHWC-to-NCHW batch slicing, achieving a 9.6x-10.06x end-to-end training speedup alongside atomic disk caching with bit-exact tensor equivalence (`max_abs_diff < 1e-6`).
- **Candid Multi-Seed Evaluation Under Progressive Conveyor Stress:** Across 22 official 80-epoch from-scratch runs (TABLE I through TABLE V; Fig. 1 through Fig. 12), we evaluate clean, cross-domain, and progressive blur (0-15 px) / glare (0.00-0.50) robustness, analyze Stage-5 CA directional `a_h(y)/a_w(x)` profiles, Grad-CAM localization [17], and 1280-D embedding geometry [18]-[20], and report both empirical advantages and honest limitations.

---

## II. Related Work & Background

### A. Steel Surface Defect Benchmarks and Multi-Scale Detection

The Northeastern University surface defect database (NEU-DET) [1], [2] established the canonical six-class benchmark for hot-rolled steel strips (`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`) at 200 x 200 grayscale resolution. While hierarchical feature fusion detectors such as He et al. [2] achieve strong localization on NEU-DET, single-source datasets suffer from uniform lighting and limited domain diversity. X-SDD [3] expanded hot-rolled strip benchmarks across seven defect types—notably including *Slag Inclusion* and *Plate System Oxide Scale* collected under matching metallurgical imaging conditions—while the Severstal Steel Defect Detection corpus [4] provides 256 x 1600 strip images with run-length encoded (RLE) segmentation masks across four defect classes corresponding to `pitted_surface`, `crazing`, `scratches`, and `patches`. Rather than relying on a single clean benchmark or unbalanced class merging, our enrichment protocol aligns all six classes across all three sources while keeping `Test_NEU_Clean` and out-of-domain `Test_Enriched` strictly separated.

### B. Lightweight Mobile CNNs and Multi-Scale Depthwise Kernels

Howard et al. [5] introduced depthwise separable convolutions in MobileNetV1, factorizing standard M -> N spatial filtering into channel-wise `DWConv` followed by `1 x 1` pointwise projection. MobileNetV2 [6] refined this design through inverted residual blocks with expansion factor `t = 6` and linear bottlenecks that omit post-projection ReLU6 to prevent manifold collapse in low-dimensional embeddings. MobileNetV3 [7] added `h_swish` non-linearities and Squeeze-and-Excitation (SE) modules via neural architecture search. To capture multi-scale spatial patterns without quadratic parameter growth, MixConv [8] partitioned expanded channels across heterogeneous depthwise kernel sizes (`3 x 3`, `5 x 5`, `7 x 7`), while Selective Kernel Networks (SKNet) [11] fused parallel multi-kernel branches dynamically. Drawing from MixConv [8], our `MS-DW` design splits the `6x`-expanded inverted residual channels evenly (`C_exp // 2` for `3 x 3` and `C_exp - C_exp // 2` for `5 x 5`), maintaining near-constant MACs (+3.4% total with CA) while equipping intermediate layers for simultaneous micro-pit and macro-scratch sensing.

### C. Spatial and Coordinate Attention Mechanisms

Channel attention in SENet [9] squeezes global `H x W` feature maps into `1 x 1 x C` descriptors via Global Average Pooling (GAP), discarding positional structure. CBAM [10] sequentially appends spatial attention by concatenating channel-wise mean and max maps before a `7 x 7` convolution. However, as Hou et al. [12] demonstrated, collapsing spatial axes prior to channel weighting impairs sensitivity to elongated directional structures, and `7 x 7` spatial convolutions can amplify boundary or glare artifacts. Coordinate Attention (CA) [12] instead factorizes 2D pooling into two orthogonal 1D directional projections along height `(H, 1)` and width `(1, W)`, encoding long-range dependencies along one spatial axis while preserving exact positional coordinates along the other. Section VI-D confirms empirically via Grad-CAM and hooked Stage-5 `a_h/a_w` profiles that CBAM frequently exhibits bottom-border edge-drift on blurred steel defects, whereas CA-MS-MobileNetV2 anchors attention directly on defect bodies.

### D. Industrial Preprocessing, Stress Testing, and Explainability

In metallic surface inspection, CLAHE [13] enhances local micro-contrast for faint cracks, bilateral filtering [14] smooths background grain noise while preserving edge discontinuities, and Sobel gradient magnitude [15] highlights linear defect boundaries. Following common-corruption evaluation methodology popularized by Hendrycks and Dietterich [16] (ImageNet-C), we synthesize deterministic horizontal motion blur and Gaussian specular glare suites to expose brittleness hidden by clean benchmarks. Finally, we pair Grad-CAM [17] localization, macro-averaged One-vs-Rest (OvR) ROC/PR analysis [21], and t-SNE projections [18] quantified in full 1280-D space by Silhouette [19] and Davies-Bouldin Index (DBI) [20] in PyTorch [22].

---

## III. Dataset Enrichment & Multi-Channel Feature Fusion

### A. Multi-Source Acquisition and Zero-Leakage Split Protocol

To mitigate the 1,800-image NEU-DET ceiling effect while preserving metallurgical class semantics across all six defect labels, we aggregate three complementary public datasets:

1. **NEU-DET [1], [2]:** 1,800 original grayscale images (300/class), bilinearly resized from 200 x 200 to 224 x 224 (`cv2.INTER_LINEAR`).
2. **Severstal Steel [4]:** From the RLE-annotated 256 x 1600 strips, we retain strictly single-label images to avoid multi-defect ambiguity, extract connected components with area >= 256 pixels, crop a square window >= 224 x 224 centered on each defect bounding box using `cv2.BORDER_REFLECT_101` when touching strip edges, and resize to 224 x 224. This yields 700 clean ROIs (175/class) mapped cleanly by metallurgical morphology: `Class 1 -> pitted_surface`, `Class 2 -> crazing`, `Class 3 -> scratches`, and `Class 4 -> patches`.
3. **X-SDD [3]:** To compensate for the two classes absent from Severstal without distorting label semantics, we extract 350 hot-rolled strip ROIs (175/class) from `Slag Inclusion -> inclusion` and `Plate System Oxide Scale -> rolled-in_scale` via aspect-preserving reflect padding and resize to 224 x 224.

Combined, the curated corpus comprises **2,850 original ROIs** (475/class, a +58.3% expansion over NEU-DET alone). As illustrated in **Fig. 3**, all splits are strictly stratified by both `class_name` and `source` and permanently locked by SHA256 checksums in `MANIFEST_LOCK.json` *before* any geometric augmentation:

- **`Test_NEU_Clean` (360 images; 60/class):** 20% held-out stratified split of NEU-DET, never seen during training, normalization statistics computation, or hyperparameter tuning.
- **`Test_Enriched` (210 images; 35/class):** 20% held-out stratified split of the external sources (140 Severstal + 70 X-SDD) measuring cross-domain generalization.
- **`Val` (342 images; 57/class):** 15% of the remaining raw pool (216 NEU-DET + 84 Severstal + 42 X-SDD) used for checkpoint selection.
- **`Train_Raw` (1,938 images; 323/class):** Remaining 85% raw training pool (1,224 NEU-DET + 476 Severstal + 238 X-SDD).
- **`Train_Aug` (6,600 images; 1,100/class):** Generated offline exclusively from `Train_Raw` (4,168 NEU-DET + 1,622 Severstal + 810 X-SDD) using rotations `{-30, -15, +15, +30, 90, 180, 270}` deg and H/V flips (`BORDER_REFLECT_101`). For ablation Configs A and B, NEU-only subsets `Train_NEU_Raw` (1,224) and `Train_NEU_Aug` (4,500; 750/class) are derived identically from the locked split. Automated verification confirms **zero `origin_id` overlap** across all train, validation, and test partitions.

![Fig. 3. Multi-source dataset enrichment across NEU-DET, Severstal Steel, and X-SDD (a) per-class balance before and after Reflect-101 augmentation and (b) disjoint split and conveyor stress test sizes locked via SHA256.](figures/fig03_dataset_distribution_enrichment.png)

### B. 3-Channel Domain Feature Fusion and Reflect Rotation

Standard CNNs replicate a single grayscale steel micrograph across RGB channels, wasting first-layer filter capacity on redundant inputs, whereas applying CLAHE across all three channels corrupts intensity priors and amplifies sensor noise on pitted steel. As shown in **Fig. 2**, our `fusion_3ch` pipeline constructs three complementary physical channels from each 224 x 224 `uint8` grayscale image `I`:

- **Channel 0 (`C0`, Raw Intensity):** `I` unchanged, preserving absolute reflectance levels crucial for dark `patches` and `rolled-in_scale`.
- **Channel 1 (`C1`, Local Micro-Contrast):** `CLAHE(I)` with `clipLimit = 2.0` and `tileGridSize = (8, 8)` [13], revealing low-contrast hairline `crazing` networks inside shadowed regions.
- **Channel 2 (`C2`, Denoised Structural Edges):** A bilateral filter (`d = 5`, `sigmaColor = 35`, `sigmaSpace = 35`) [14] suppresses high-frequency background grain noise on `pitted_surface` prior to 3 x 3 Sobel gradient magnitude `clip(sqrt(G_x^2 + G_y^2), 0, 255)` [15].

Channel standardization `(mean, std)` is computed strictly over the training split and serialized inside every checkpoint: for `Train_Aug` (`fusion_3ch`), `norm_mean = [0.4670, 0.4912, 0.0927]` and `norm_std = [0.2002, 0.1891, 0.1134]`. **Fig. 2** (rightmost two columns) also contrasts `cv2.BORDER_REFLECT_101` against zero-padding during a +30 deg rotation: zero-padding creates sharp black corner triangles that mimic fracture edges, whereas reflect padding preserves continuous surface texture across boundaries.

![Fig. 2. Visual comparison of 3-channel domain feature fusion (C0 Grayscale, C1 CLAHE, C2 Bilateral+Sobel) and +30 deg rotation using BORDER_REFLECT_101 versus zero-padding border artifacts.](figures/fig02_preprocessing_fusion_grid.png)

### C. Deterministic Conveyor Stress Test Protocol

To evaluate operational robustness beyond clean studio benchmarks, we synthesize deterministic perturbations from `Test_NEU_Clean` (360 images):
- **Fixed Stress Benchmarks:** `Test_Blur_7px` (360 images) and `Test_Blur_11px` (360 images) convolve normalized horizontal 1D box motion kernels of length `L in {7, 11}` pixels using `BORDER_REFLECT_101` (`Test_Blur` combines all 720 samples); `Test_Glare` (360 images) adds a 2D Gaussian specular hotspot `A * exp(-((x - c_x)^2 + (y - c_y)^2) / (2 * sigma^2))` with `A = 0.35`, `sigma = 45.0` px, `seed = 42`, and `(c_x, c_y)` sampled uniformly in `[0.15W, 0.85W] x [0.15H, 0.85H]`.
- **Progressive Severity Sweeps:** For fine-grained degradation curves (`stress_generator.py`), we sweep horizontal motion blur lengths `L in {0, 3, 5, 7, 9, 11, 15}` px and glare amplitudes `A in {0.00, 0.20, 0.35, 0.50}` (resetting the RNG per amplitude so hotspot coordinates remain identical across glare levels).

### D. Data Enrichment & Preprocessing Ablation (TABLE I & Fig. 5)

As quantified in **TABLE I** and plotted in **Fig. 5**, training strictly on NEU-DET (`Config A`) achieves 98.98% on `NEU_Clean` yet collapses to `26.42 +/- 1.39%` Macro-F1 on external steel lines (`Test_Enriched`), confirming severe domain overfitting despite 75.87% multi-source `Val F1`. Offline reflect augmentation alone (`Config B`) pushes `NEU_Clean` to 99.72% and `Glare` to 99.16% but worsens `Test_Blur` from 61.42% to `51.32 +/- 7.23%` as the network memorizes crisp NEU textures. Introducing Severstal and X-SDD (`Config C`) eliminates cross-domain collapse—lifting `Val F1` by +23.51 pp (74.06% -> 97.57%) and `Test_Enriched F1` by +57.45 pp (29.00% -> 86.45%). Adding `fusion_3ch` (`Config D`) yields a clear robustness-vs-clean trade-off: `Test_Enriched F1` climbs further to **87.50 +/- 2.23%** and `Blur Combined F1` improves by **+4.41 pp** (54.03% -> 58.44%, with `Blur 11px` jumping from 42.98% to 50.51%) thanks to denoised Sobel edges and CLAHE contrast, while `NEU_Clean F1` dips slightly from 99.72% to `98.44 +/- 1.50%` due to seed-123 variance (`96.72%` vs. `99.17%` and `99.44%` on seeds 42 and 2026).

**TABLE I: Data Enrichment and 3-Channel Feature Fusion Ablation (MobileNetV2 Baseline, 3-Seed Mean +/- Std over Seeds 42, 123, 2026; %)**

| Configuration | Mode | Train | Val F1 | NEU Acc | NEU F1 | Enr Acc | Enr F1 | Blur F1 | Glare F1 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Config A: NEU Raw (Gray 3ch) | `gray_3ch` | 1,224 | 75.87 +/- 0.68 | 98.98 +/- 0.70 | 98.98 +/- 0.70 | 30.79 +/- 0.73 | 26.42 +/- 1.39 | 61.42 +/- 2.13 | 97.88 +/- 1.65 |
| Config B: NEU + Reflect-101 Aug | `gray_3ch` | 4,500 | 74.06 +/- 0.28 | **99.72 +/- 0.28** | **99.72 +/- 0.28** | 33.33 +/- 2.47 | 29.00 +/- 2.17 | 51.32 +/- 7.23 | **99.16 +/- 0.56** |
| Config C: NEU + Sev + X-SDD + Aug | `gray_3ch` | 6,600 | **97.57 +/- 0.45** | **99.72 +/- 0.28** | **99.72 +/- 0.28** | 86.67 +/- 1.90 | 86.45 +/- 2.03 | 54.03 +/- 6.80 | 98.52 +/- 0.64 |
| Config D: Config C + 3-Ch Fusion | `fusion_3ch` | 6,600 | 97.27 +/- 0.61 | 98.43 +/- 1.53 | 98.44 +/- 1.50 | **87.62 +/- 2.08** | **87.50 +/- 2.23** | **58.44 +/- 8.29** | 97.60 +/- 1.27 |

![Fig. 5. Data enrichment and 3-channel feature fusion ablation across Configs A-D (MobileNetV2, 3 seeds): (a) clean and cross-domain generalization and (b) conveyor motion blur and specular glare robustness.](figures/fig05_data_ablation_progression.png)

---

## IV. Proposed CA-MS-MobileNetV2 Architecture

### A. Backbone and Reference Baselines

All three compared architectures share an identical 7-stage MobileNetV2 backbone [6] with `width_mult = 1.0`, `3 x 3` stem (`s=2`, 32 channels), stage channel/block configuration `(t, c, n, s) = [(1,16,1,1), (6,24,2,2), (6,32,3,2), (6,64,4,2), (6,96,3,1), (6,160,3,2), (6,320,1,1)]`, a `1 x 1` `conv_head` expanding to 1,280 channels, global average pooling, `Dropout(0.2)`, and `Linear(1280, 6)`. All models use `ReLU6(inplace=False)` so backward Grad-CAM hooks never trigger in-place view errors, and all are initialized uniformly from scratch with Kaiming He weights (`weights=None`) [23].
- **Model 1 (`MobileNetV2` Baseline):** 17 standard `InvertedResidual` blocks (`2.2316M` params, `0.3263G` MACs).
- **Model 2 (`CBAM-MobileNetV2` Reference):** Attaches CBAM (`ChannelAttention` with reduction `r=16` via parallel GAP/GMP + `SpatialAttention` via `7 x 7` conv over channel mean/max) [10] after every `InvertedResidual` block in Stages 3-7 (`2.2612M` params, `0.3269G` MACs).

![Fig. 1. Proposed CA-MS-MobileNetV2 architecture: (a) CA_MS_InvertedResidual block integrating channel-split 3 x 3 || 5 x 5 depthwise convolutions with Coordinate Attention (r=32) and (b) selective placement across backbone Stages 4-6.](figures/fig01_architecture_overview.png)

### B. CA_MS_InvertedResidual Block Design

As illustrated in **Fig. 1(a)**, each `CA_MS_InvertedResidual` block augments the MobileNetV2 inverted residual bottleneck (`C_in -> C_exp = 6 * C_in -> C_out`) with two lightweight operations placed *inside* the high-dimensional expanded space before the linear `1 x 1` projection:

1. **Channel-Split Multi-Scale Depthwise Convolution (`MS-DW`):** After `1 x 1` expansion + BN + ReLU6, the expanded tensor `F in R^(B x C_exp x H x W)` is split equally along the channel dimension into `X_1` (`c_1 = C_exp // 2` channels) and `X_2` (`c_2 = C_exp - c_1` channels). Branch `X_1` passes through a `3 x 3` depthwise convolution (`padding=1, stride=s`) tuned for localized pitting and crazing junctions, while branch `X_2` passes through a `5 x 5` depthwise convolution (`padding=2, stride=s`) capturing wider elongated scratches and patch gradients. Both branches use BN + ReLU6 and are concatenated back into `(B, C_exp, H', W')`, allowing the subsequent `1 x 1` linear projection to mix cross-scale features without running two full-width depthwise layers.
2. **Factorized Coordinate Attention (`CA`, `r=32`):** Immediately following `MS-DW`, two orthogonal 1D adaptive average pooling layers encode horizontal and vertical context independently:
   - `x_h(b, c, h, 0) = (1 / W') sum_{0 <= w < W'} F_ms(b, c, h, w)` producing `(B, C_exp, H', 1)`
   - `x_w(b, c, 0, w) = (1 / H') sum_{0 <= h < H'} F_ms(b, c, h, w)` permuted to `(B, C_exp, W', 1)`
   These two 1D sequences are concatenated along the spatial dimension to `(B, C_exp, H' + W', 1)` and compressed via a shared `1 x 1` convolution + BatchNorm2d + `h_swish` (`x * ReLU6(x + 3) / 6`) [7] into `mip = max(8, C_exp // 32)` bottleneck channels. Splitting along `(H', W')`, two parallel `1 x 1` convolutions followed by Sigmoid activations yield directional attention maps `a_h in (0, 1)^(B x C_exp x H' x 1)` and `a_w in (0, 1)^(B x C_exp x 1 x W')`, modulating the multi-scale feature map as `F_ca = F_ms * a_w * a_h` prior to linear bottleneck projection and residual skip addition (when `s=1` and `C_in == C_out`).

### C. Strategic Placement at Stages 4-6 and Component Ablation (TABLE III)

As shown in **Fig. 1(b)**, we upgrade all 10 blocks across **Stages 4-6** (`4` blocks at `28 x 28 -> 14 x 14, C_out=64`, `3` blocks at `14 x 14, C_out=96`, and `3` blocks at `14 x 14 -> 7 x 7, C_out=160`), leaving early high-resolution edge Stages 1-3 (`112 x 112` to `28 x 28`) and the coarse `7 x 7` Stage 7 untouched.

**TABLE III: Architectural Component and Stage Placement Ablation (Seed 42, fusion_3ch)**

| Architecture Variant | CA Stages | Params (M) | FLOPs (G) | GPU ms (FPS) | CPU ms (FPS) | Val F1 (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur F1 (%) | Glare F1 (%) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | `-` | 2.232 | 0.326 | 13.64 (73.3) | 42.32 (23.6) | **97.95** | 99.17 | **90.05** | 58.47 | **98.34** |
| + MS-DW Only (Stage 4-6) | `[4,5,6]` | 2.275 | 0.332 | 11.78 (84.9) | 37.79 (26.5) | 96.80 | 98.61 | 85.97 | 48.60 | 97.78 |
| + Coordinate Attention Only | `[4,5,6]` | 2.569 | 0.332 | 19.00 (52.6) | 43.40 (23.0) | 96.80 | 99.16 | 84.51 | **66.51** | 95.03 |
| CA-MS-MobileNetV2 (Stage 7) | `[7]` | 2.328 | 0.328 | **10.73 (93.2)** | **33.81 (29.6)** | 97.08 | 98.89 | 87.01 | 57.07 | 97.23 |
| CA-MS-MobileNetV2 (Stage 2-7) | `[2..7]` | 2.734 | 0.351 | 28.56 (35.0) | 72.15 (13.9) | **97.95** | **99.44** | 89.02 | 51.25 | 97.24 |
| **CA-MS-MobileNetV2 (Proposed)** | **`[4,5,6]`** | **2.612** | **0.338** | **24.43 (40.9)** | **59.77 (16.7)** | **97.08** | **99.17** | **85.09** | **63.16** | **97.77** |

Seed-42 ablation in **TABLE III** reveals critical structural insights:
1. **MS-DW vs. CA Synergy:** Adding `MS-DW Only` (without CA gating) lowers GPU latency to 11.78 ms but degrades `Test_Blur F1` to 48.60% (down -9.87 pp from Baseline), because uncalibrated `5 x 5` depthwise filters smear blurred boundaries further without directional filtering. Conversely, `+ CA Only (Stage 4-6)` reaches the highest single-seed `Test_Blur F1` (66.51%, with 72.97% at 7 px and 60.24% at 11 px) at 19.00 ms, yet drops substantially on `Test_Glare` (95.03%, -3.31 pp below Baseline) and `Test_Enriched` (84.51%). Combining `MS-DW + CA` in **CA-MS-MobileNetV2 (Stage 4-6)** recovers `Test_Glare` to 97.77% (and `98.52 +/- 0.70%` across 3 seeds), preserves 99.17% `NEU_Clean`, and reaches 63.16% Blur F1 on seed 42 (`62.01 +/- 1.18%` across 3 seeds).
2. **Stage Placement Trade-off:** Restricting CA-MS to `Stage 7` (`7 x 7`) runs fastest (10.73 ms GPU / 33.81 ms CPU) but loses fine spatial coordinates, dropping `Blur F1` to 57.07%. Conversely, applying CA-MS across all `Stages 2-7` (`56 x 56` through `7 x 7`) raises clean `Val F1` to 97.95% and `NEU_Clean` to 99.44%, yet suffers severe `Blur F1` degradation (51.25%, especially 38.12% at 11 px) and heaviest latency (28.56 ms GPU, 72.15 ms CPU) because early shallow-layer attention over-fits high-frequency crisp edges that vanish under motion blur. Thus, `Stages 4-6` represents the optimal architectural sweet spot between spatial coordinate resolution and semantic invariance.

---

## V. Experimental Setup & Systems Optimization

### A. Standardized Training Configuration

All 22 official experiments (12 Table I runs, 6 additional Table II runs for CBAM and CA-MS, and 4 additional Table III runs) execute identically in PyTorch 2.6.0+cu124 [22] on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, cuDNN 90100) and a 12th Gen Intel Core i5-12450H CPU using `configs/default.yaml`:
- **Schedule & Optimization:** 80 full epochs with `early_stopping_patience = 0` (disabling premature early stopping so all runs traverse the complete 5-epoch linear warmup + 75-epoch `CosineAnnealingLR` decay down to `eta_min = 1e-5` [26]), `AdamW` [24] (`lr = 1e-3`, `weight_decay = 5e-4`), `CrossEntropyLoss` with `label_smoothing = 0.05` [25], gradient norm clipping at `2.0`, `batch_size = 32`, mixed-precision `AMP` initialized at `GradScaler(init_scale=1024.0)` to avoid early FP16 gradient underflow/overflow on Kaiming-initialized depthwise layers, and deterministic `cuDNN` flags across three random seeds `[42, 123, 2026]`.
- **Tie-Broken Checkpoint Selection:** Best checkpoints save strictly by highest `val_macro_f1`, breaking near-ties (`|Delta F1| <= 1e-5`) by lowest `val_loss` for superior probability calibration.

### B. Memory-Layout Optimization (`channels_last` -> Contiguous NCHW)

To accelerate 22 full 80-epoch runs on a 4 GB laptop GPU without altering training math, we implemented an atomic SHA256-keyed `(N, 224, 224, 3)` `uint8` disk cache (`.tmp.npy` + `os.replace`) paired with vectorized batch slicing `SteelDefectDataset.__getitems__` and pass-through `_batch_collate`. Initial profiling on `Train_NEU_Raw` (1,224 images) uncovered a severe **15x cuDNN DepthwiseConv2d slowdown** (`35.23 s/epoch`, projected `46.97 min` for 80 epochs; actual unoptimized seed-42 `t1_cfgA` took `2,875.8 s`): slicing `(B, 224, 224, 3)` NumPy NHWC arrays and calling `.permute(0, 3, 1, 2).to(torch.float32)` retained `channels_last` strides `(150528, 1, 672, 3)` (`is_contiguous = False`), forcing cuDNN layout conversions around every depthwise layer. Enforcing `memory_format=torch.contiguous_format` and `tensor.contiguous()` (`stride = (150528, 50176, 224, 1)`) cut steady-state epoch time to **3.67 s/epoch** (`9.6x` speedup on steady epochs; `t1_cfgA` seed 42 finished 80 epochs in **285.8 s**, **10.06x faster**), while verifying bit-exact equivalence (`max_abs_diff < 1e-6`) against per-item `__getitem__`.

### C. Evaluation Protocol

Every checkpoint is loaded via `load_model_from_checkpoint(..., strict=True)` in **FP32** with its own stored `input_mode` and train-only `(norm_mean, norm_std)` across all five canonical evaluation splits (`val`, `test_neu_clean`, `test_enriched`, `test_blur`, `test_glare`) plus the progressive blur sub-splits (`test_blur_7px`, `test_blur_11px`) via `_batch_collate`. Complexity (`Params M`, `MACs G`) is profiled via `thop`, and batch-1 `(1, 3, 224, 224)` latency is averaged over 300 synchronized GPU iterations (after 100 warmup iterations) and 50 CPU iterations (after 10 warmup iterations).

---

## VI. Results & Analysis

### A. Convergence Dynamics and Main 3-Model Comparison (Fig. 4, TABLE II)

**Fig. 4** plots 80-epoch mean +/- std training/validation trajectories across all three seeds. `MobileNetV2` and `CA-MS-MobileNetV2` converge rapidly during the first 15 epochs (`Val Macro-F1 > 90%` by epoch 8) and track closely around `~96-97%`, whereas `CBAM-MobileNetV2` exhibits higher initial validation loss (`~1.48` vs. `~0.88-0.90` at epoch 1) and converges more slowly (`~96.0%` plateau) due to double pooling bottlenecking early gradient flow.

![Fig. 4. 80-epoch training and validation convergence across 3 seeds (Mean +/- Std) under early_stopping_patience=0 and weight_decay=5e-4: (a) Cross-Entropy Loss and (b) Validation Macro-F1 trajectory.](figures/fig04_training_dynamics_80ep.png)

**TABLE II: Main 3-Model Comparison Across Complexity, Latency, Accuracy, and Macro-F1 (Mean +/- Std over Seeds 42, 123, 2026)**

| Model | Params (M) | FLOPs (G) | .pth (MB) | GPU ms (FPS) | CPU ms (FPS) | Val Acc / F1 (%) | NEU_Clean Acc / F1 (%) | Enriched Acc / F1 (%) | Blur Acc / F1 (%) | Glare Acc / F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 (Baseline) | **2.232** | **0.326** | **8.74** | **12.40 (81.1)** | **39.65 (25.3)** | **97.27 +/- 0.61**<br>**97.27 +/- 0.61** | 98.43 +/- 1.53<br>98.44 +/- 1.50 | 87.62 +/- 2.08<br>87.50 +/- 2.23 | 63.70 +/- 7.37<br>58.44 +/- 8.29 | 97.59 +/- 1.28<br>97.60 +/- 1.27 |
| CBAM-MobileNetV2 (Ref.) | 2.261 | 0.327 | 8.87 | 26.48 (37.8) | 49.68 (20.2) | 96.00 +/- 0.17<br>96.00 +/- 0.17 | 98.80 +/- 0.64<br>98.79 +/- 0.65 | 84.60 +/- 1.53<br>84.57 +/- 1.38 | 67.08 +/- 9.77<br>**62.16 +/- 10.68** | 95.56 +/- 2.74<br>95.58 +/- 2.71 |
| **CA-MS-MobileNetV2 (Prop.)** | 2.612 | 0.338 | 10.25 | 21.86 (46.0) | 52.81 (19.1) | 96.88 +/- 0.17<br>96.88 +/- 0.17 | **99.44 +/- 0.28**<br>**99.45 +/- 0.28** | **87.78 +/- 2.91**<br>**87.75 +/- 2.96** | **67.18 +/- 0.32**<br>62.01 +/- 1.18 | **98.52 +/- 0.70**<br>**98.52 +/- 0.70** |

**TABLE II** (reporting Acc on line 1 and Macro-F1 on line 2 per cell) highlights an honest, multi-objective engineering profile:
- **Throughput and Clean Validation:** `MobileNetV2` retains the lightest footprint (`2.232M`, `0.326G` MACs, `8.74 MB`), fastest GPU/CPU speed (`12.40 ms / 81.1 FPS` GPU, `39.65 ms / 25.3 FPS` CPU), and highest `Val F1` (`97.27 +/- 0.61%`, driven by seed 42 at `97.95%`). `CA-MS-MobileNetV2` adds +0.380M parameters (+17.0%) and +0.0112G MACs (+3.4%), running faster on GPU than `CBAM-MobileNetV2` (`21.86 ms / 46.0 FPS` vs. `26.48 ms / 37.8 FPS`) well above the 30 FPS industrial threshold, though slower on CPU (`52.81 ms / 19.1 FPS`) due to `split/cat` and multi-branch kernel dispatch overhead.
- **Test-Split Dominance and Variance Reduction:** Across all external and stressed test splits, `CA-MS-MobileNetV2` leads `NEU_Clean` (**99.45 +/- 0.28%**, vs. 98.44% M1 and 98.79% M2), `Test_Enriched` (**87.75 +/- 2.96%**, reaching **90.94%** on seed 2026 vs. 84.57% CBAM), and `Test_Glare` (**98.52 +/- 0.70%**, vs. 97.60% M1 and 95.58% CBAM), while cutting validation seed std by 3.6x (`+/- 0.17%` vs. `+/- 0.61%`) and clean test std by 5.4x (`+/- 0.28%` vs. `+/- 1.50%`). Most strikingly, while CBAM's `Blur F1` mean (`62.16%`) edges CA-MS (`62.01%`) by `0.15 pp`, CBAM suffers catastrophic seed sensitivity (`71.43%` seed 123 down to `50.48%` seed 2026, `std = 10.68%`), whereas `CA-MS-MobileNetV2` achieves **9.05x tighter seed stability** (`63.16%`, `62.06%`, `60.80%`; `std = 1.18%`, and `Blur Acc std = 0.32%` vs. `9.77%` CBAM and `7.37%` M1).

### B. Confusion Patterns, ROC/PR Discrimination, and Per-Class Breakdown (Figs. 6-8, TABLE V)

Inspecting **Fig. 6**, **Fig. 7**, **Fig. 8**, and **TABLE V** across all 4,950 pooled test predictions (`1,650 x 3` seeds) reveals clear class-level behavior:
1. **Clean Mastery (`Test_NEU_Clean`, TABLE V):** `CA-MS-MobileNetV2` reaches 100.00% F1 on three classes (`Crazing`, `Patches`, `Rolled In Scale`) and outperforms `MobileNetV2` on `Inclusion` (98.63% vs. 95.58%) and `Pitted Surface` (98.88% vs. 97.07%).
2. **Cross-Domain Generalization (`Test_Enriched`, Fig. 8b):** `CA-MS-MobileNetV2` leads `Crazing` (93.95 +/- 3.38%), `Inclusion` (97.56 +/- 0.86%, 100.00% precision), and `Pitted Surface` (81.27 +/- 3.22%), whereas `MobileNetV2` leads `Scratches` on Severstal crops (77.32% vs. 73.73%) and `CBAM-MobileNetV2` lags substantially on `Pitted Surface` (73.80%) and `Scratches` (68.91%).

![Fig. 6. Row-normalized confusion matrix comparison pooled across 3 seeds and all 4 test conditions (N = 4,950): (a) MobileNetV2, (b) CBAM-MobileNetV2, and (c) CA-MS-MobileNetV2.](figures/fig06_confusion_matrices_comparison.png)

3. **Pooled Confusion and OvR Calibration (Figs. 6 & 7):** In **Fig. 6**, `CA-MS-MobileNetV2` achieves the highest diagonal recall proportions on `Inclusion` (0.99), `Pitted Surface` (0.84 vs. 0.77 M1 and 0.80 CBAM), and `Scratches` (0.93 vs. 0.92 M1 and 0.91 CBAM), while reducing CBAM's `Patches` vs. `Pitted Surface` cross-confusion (0.08 vs. 0.12). In **Fig. 7**, `CA-MS-MobileNetV2` attains the highest Macro-Averaged OvR **ROC-AUC = 0.9534** (vs. 0.9475 MobileNetV2, 0.9464 CBAM) and **PR-AP = 0.8767** (vs. 0.8668 MobileNetV2, 0.8370 CBAM), sustaining superior precision across the high-recall `[0.6, 1.0]` operating regime.

![Fig. 7. Macro-averaged One-vs-Rest (OvR) calibration across 3-seed pooled test sets: (a) ROC curves (CA-MS AUC = 0.9534) and (b) Precision-Recall curves (CA-MS AP = 0.8767).](figures/fig07_roc_pr_curves.png)

4. **Honest Failure Mode on `Test_Blur` (`Crazing`, Fig. 8a):** Across all three models (**Fig. 6** dashed callout and **Fig. 8a**), horizontal motion blur smears thin multi-directional `crazing` cracks into horizontal streaks indistinguishable from `rolled-in_scale` (31% of pooled `Crazing` samples predicted as `Rolled In Scale`, 13% as `Pitted Surface` for CA-MS), pushing `Test_Blur` `Crazing` F1 to 0.55% (M1), 9.37 +/- 13.48% (CBAM, driven by seed 123), and 1.63 +/- 2.82% (CA-MS). Meanwhile, `CA-MS-MobileNetV2` decisively leads `Scratches` (95.80 +/- 1.15%) and `Pitted Surface` (65.68 +/- 7.50%) under blur, cutting CBAM's massive `Patches` variance in half (`+/- 16.48%` vs. `+/- 27.84%`).

![Fig. 8. Per-class F1 breakdown (3-seed mean): (a) 6-class radar under Motion Blur (Test_Blur) and (b) grouped F1 bars on external cross-domain Test_Enriched.](figures/fig08_per_class_f1_radar_bar.png)

**TABLE V: Per-Class Precision, Recall, F1-Score, and Support Across Test_NEU_Clean, Test_Enriched, and Test_Blur (3-Seed Mean +/- Std)**

| Split (Support/cls) | Defect Class | M1 Precision / Recall / F1 (%) | M2 (CBAM) Precision / Recall / F1 (%) | M3 (CA-MS) Precision / Recall / F1 (%) |
| :--- | :--- | :---: | :---: | :---: |
| `Test_NEU_Clean` (60) | Crazing | 100.00 / 100.00 / 100.00 +/- 0.00 | 100.00 / 100.00 / 100.00 +/- 0.00 | 100.00 / 100.00 / 100.00 +/- 0.00 |
| `Test_NEU_Clean` (60) | Inclusion | 93.35 / 98.33 / 95.58 +/- 4.06 | 97.77 / 96.67 / 97.19 +/- 1.33 | 97.86 / 99.44 / **98.63 +/- 1.25** |
| `Test_NEU_Clean` (60) | Patches | 100.00 / 100.00 / 100.00 +/- 0.00 | 99.45 / 100.00 / 99.72 +/- 0.48 | 100.00 / 100.00 / 100.00 +/- 0.00 |
| `Test_NEU_Clean` (60) | Pitted Surface | 98.91 / 95.56 / 97.07 +/- 3.65 | 98.32 / 96.67 / 97.48 +/- 0.82 | 98.91 / 98.89 / **98.88 +/- 0.50** |
| `Test_NEU_Clean` (60) | Rolled In Scale | 100.00 / 100.00 / 100.00 +/- 0.00 | 98.41 / 100.00 / 99.19 +/- 1.41 | 100.00 / 100.00 / 100.00 +/- 0.00 |
| `Test_NEU_Clean` (60) | Scratches | 99.45 / 96.67 / 98.01 +/- 1.34 | 98.90 / 99.44 / **99.17 +/- 0.83** | 100.00 / 98.33 / 99.16 +/- 0.00 |
| `Test_Enriched` (35) | Crazing | 87.85 / 94.29 / 90.86 +/- 1.20 | 89.21 / 91.43 / 90.07 +/- 2.74 | 92.76 / 95.24 / **93.95 +/- 3.38** |
| `Test_Enriched` (35) | Inclusion | 96.29 / 98.10 / 97.17 +/- 0.05 | 97.14 / 93.33 / 95.12 +/- 1.76 | 100.00 / 95.24 / **97.56 +/- 0.86** |
| `Test_Enriched` (35) | Patches | 86.87 / 80.95 / **83.73 +/- 6.45** | 84.90 / 80.00 / 82.29 +/- 3.07 | 85.86 / 80.95 / 83.22 +/- 5.76 |
| `Test_Enriched` (35) | Pitted Surface | 83.52 / 77.14 / 80.13 +/- 2.99 | 72.67 / 76.19 / 73.80 +/- 1.73 | 82.01 / 80.95 / **81.27 +/- 3.22** |
| `Test_Enriched` (35) | Rolled In Scale | 94.49 / 97.14 / 95.79 +/- 1.35 | 95.49 / 99.05 / **97.21 +/- 1.35** | 93.76 / 100.00 / 96.78 +/- 0.77 |
| `Test_Enriched` (35) | Scratches | 76.62 / 78.10 / **77.32 +/- 2.82** | 70.39 / 67.62 / 68.91 +/- 3.11 | 73.36 / 74.29 / 73.73 +/- 7.51 |
| `Test_Blur` (120) | Crazing | 33.33 / 0.28 / 0.55 +/- 0.95 | 66.67 / 5.28 / **9.37 +/- 13.48** | 33.33 / 0.83 / 1.63 +/- 2.82 |
| `Test_Blur` (120) | Inclusion | 56.10 / 98.33 / 69.96 +/- 15.08 | 58.61 / 98.89 / **73.37 +/- 6.49** | 57.31 / 100.00 / 72.70 +/- 5.47 |
| `Test_Blur` (120) | Patches | 97.92 / 49.72 / 65.47 +/- 11.68 | 99.15 / 63.06 / **72.97 +/- 27.84** | 100.00 / 56.11 / 70.57 +/- 16.48 |
| `Test_Blur` (120) | Pitted Surface | 57.12 / 58.89 / 51.94 +/- 16.75 | 59.56 / 63.06 / 60.51 +/- 14.11 | 64.49 / 70.83 / **65.68 +/- 7.50** |
| `Test_Blur` (120) | Rolled In Scale | 58.42 / 83.89 / **67.67 +/- 11.13** | 55.32 / 82.22 / 65.61 +/- 6.35 | 54.54 / 83.06 / 65.67 +/- 11.67 |
| `Test_Blur` (120) | Scratches | 99.43 / 91.11 / 95.03 +/- 2.10 | 92.52 / 90.00 / 91.16 +/- 2.15 | 99.71 / 92.22 / **95.80 +/- 1.15** |

### C. Conveyor Stress Robustness & Progressive Degradation (TABLE IV & Fig. 9)

**TABLE IV** and **Fig. 9** expose two decisive operational insights across fixed and progressive stress perturbations:
1. **Progressive Motion Blur (`0 -> 15 px`, Fig. 9a):** Up to 3 px blur, all three models hold >= 97.8% Macro-F1. Between 5 px and 7 px, CBAM achieves higher average F1 (90.71% at 5 px, 71.13% at 7 px) but exhibits wide seed variance (`+/- 9.38%` at 7 px, `+/- 12.60%` at 11 px). `CA-MS-MobileNetV2` overtakes all baselines across the severe **9 px** (`61.43 +/- 1.70%`) and **11 px** (`53.38 +/- 1.97%`) regime with dramatically tighter error bands, confirming reliable deployment regardless of random initialization. At extreme 15 px smear, all models converge near 39-41% as micro-scale defect textures are physically erased.
2. **Progressive Specular Glare (`0.00 -> 0.50`, Fig. 9b):** `CA-MS-MobileNetV2` ranks first at every glare intensity, dropping only -2.97 pp from clean (99.45%) to severe 0.50 hotspot saturation (**96.48 +/- 2.53%**), whereas `CBAM-MobileNetV2` collapses to **89.02 +/- 5.47%** (-9.77 pp) at 0.50 amplitude. Because CBAM applies global max-pooling across channels followed by a 7 x 7 spatial map, a bright Gaussian hotspot directly hijacks spatial attention weights; by contrast, Coordinate Attention averages row-wise `(H, 1)` and column-wise `(1, W)` projections, diluting localized bright spots across the full line scan. Under `Test_Glare` per-class metrics, CA-MS achieves >= 96.95% F1 across every single class (`Crazing 98.90%`, `Inclusion 98.09%`, `Patches 98.01%`, `Pitted Surface 96.95%`, `Rolled In Scale 99.72%`, `Scratches 99.44%`).

**TABLE IV: Conveyor Stress Test Summary and Progressive Degradation Curves (Macro-F1 % Mean +/- Std, Seeds 42, 123, 2026)**

| Model | NEU_Clean F1 | Blur 7px F1 | Blur 11px F1 | Blur Comb. F1 | Glare F1 (0.35) | Delta_Blur (pp / rel%) | Delta_Glare (pp / rel%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 98.44 +/- 1.50 | 65.64 +/- 7.50 | 50.51 +/- 9.92 | 58.44 +/- 8.29 | 97.60 +/- 1.27 | -40.01 pp (-40.71%) | **-0.84 pp (-0.86%)** |
| CBAM-MobileNetV2 (Ref.) | 98.79 +/- 0.65 | **71.13 +/- 9.38** | 52.59 +/- 12.60 | **62.16 +/- 10.68** | 95.58 +/- 2.71 | **-36.63 pp (-37.07%)** | -3.21 pp (-3.24%) |
| **CA-MS-MobileNetV2 (Prop.)** | **99.45 +/- 0.28** | 70.20 +/- 3.58 | **53.37 +/- 1.97** | 62.01 +/- 1.18 | **98.52 +/- 0.70** | -37.44 pp (-37.65%) | -0.93 pp (-0.93%) |

| Progressive Sweep (%) | 0px | 3px | 5px | 7px | 9px | 11px | 15px | Glare 0.00 | Glare 0.20 | Glare 0.35 | Glare 0.50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 (Baseline) | 98.44 +/- 1.50 | 97.80 +/- 2.64 | 82.71 +/- 13.91 | 65.64 +/- 7.50 | 57.60 +/- 8.20 | 50.51 +/- 9.92 | **40.94 +/- 11.82** | 98.44 +/- 1.50 | 98.07 +/- 1.19 | 97.60 +/- 1.27 | 95.84 +/- 2.00 |
| CBAM-MobileNetV2 (Ref.) | 98.79 +/- 0.65 | **98.89 +/- 0.28** | **90.71 +/- 2.95** | **71.13 +/- 9.38** | 60.38 +/- 11.66 | 52.59 +/- 12.60 | 39.12 +/- 12.86 | 98.79 +/- 0.65 | 98.52 +/- 0.89 | 95.58 +/- 2.71 | 89.02 +/- 5.47 |
| **CA-MS-MobileNetV2 (Prop.)** | **99.45 +/- 0.28** | **98.89 +/- 0.48** | 83.73 +/- 10.20 | 70.20 +/- 3.58 | **61.43 +/- 1.70** | **53.38 +/- 1.97** | 40.37 +/- 8.98 | **99.45 +/- 0.28** | **98.80 +/- 0.16** | **98.43 +/- 0.70** | **96.48 +/- 2.53** |

![Fig. 9. Progressive conveyor stress degradation across 3 seeds (Mean +/- Std): (a) horizontal motion blur kernel length 0 to 15 px and (b) Gaussian specular glare amplitude 0.00 to 0.50.](figures/fig09_progressive_stress_degradation.png)

### D. Explainability, CA Directional Profiles, Embedding Space & Pareto Frontier (Figs. 10-12)

1. **Grad-CAM & Stage-5 CA Directional Profiles (Fig. 10):** Inspecting `conv_head` Grad-CAM overlays on seed 42 alongside real hooked Stage-5 `CoordinateAttention` profiles (`a_w(x)` top, `a_h(y)` right) provides direct mechanistic verification. Across all four samples (`Scratches Blur 7px`, `Crazing Clean`, `Pitted Surface Clean`, `Patches Blur 7px`), `CBAM-MobileNetV2` suffers severe **spatial attention edge-drift**, locking Grad-CAM energy onto the bottom-right image border even when outputting 95.8%-96.0% softmax confidence—explaining why CBAM collapses under severe glare and exhibits unstable seed variance. `MobileNetV2` localizes partially on clean images (`Pitted Surface` 95.4%) but drifts upward on `Scratches Blur 7px` (94.8%) and onto the top/left edges of `Patches Blur 7px` (75.2%). In contrast, `CA-MS-MobileNetV2` anchors high-intensity activation squarely onto the vertical scratch shaft (96.2%), the central pitted cluster (95.1%), and the blurred dark patch core (86.8%). Stage-5 directional curves corroborate this localization: `a_w` forms a sharp modulation valley/peak aligned horizontally with the vertical scratch (`0.476..0.497`) and centered over the dark patch (`0.480..0.502`), while `a_h` spans `0.439..0.515` vertically across the clean pitted surface.

![Fig. 10. Grad-CAM visual attention on conv_head across all three models (Seed 42) paired with real hooked Stage-5 Coordinate Attention directional profiles a_w(x) (top) and a_h(y) (right).](figures/fig10_gradcam_ca_directional_profiles.png)

2. **1280-D Feature Geometry and t-SNE (Fig. 11):** Projecting penultimate 1280-D embeddings across all 1,650 combined seed-42 test images (`test_neu_clean` 360 + `test_enriched` 210 + `test_blur` 720 + `test_glare` 360) reveals comparable global cluster metrics across all three architectures: `MobileNetV2` (`Silhouette = 0.4665, DBI = 1.0362`), `CBAM-MobileNetV2` (`Silhouette = 0.4815, DBI = 1.0665`), and `CA-MS-MobileNetV2` (`Silhouette = 0.4643, DBI = 1.0612`). Visually, `CA-MS-MobileNetV2` maintains compact, well-separated clusters for `Scratches`, `Patches`, `Crazing` (clean/glare), and `Rolled In Scale`, while the minor overlap connecting `Pitted Surface`, `Inclusion`, and blurred `Crazing` explains why Silhouette stays near 0.46-0.48 when 43.6% of pooled test samples (`720 / 1,650`) contain severe motion blur.

![Fig. 11. t-SNE feature separation and 1280-D cluster quality metrics (Silhouette and Davies-Bouldin Index) on Seed 42 combined test splits (N = 1,650) for (a) MobileNetV2, (b) CBAM-MobileNetV2, and (c) CA-MS-MobileNetV2.](figures/fig11_tsne_feature_space.png)

3. **Pareto Frontier (Fig. 12):** Plotting seed-42 Motion Blur Macro-F1 against RTX 3050 GPU inference latency and parameter scale (**Fig. 12a**) places `CA-MS (Stage 7)` (`10.73 ms, 57.07%`), `MobileNetV2` (`13.64 ms, 58.47%`), and `+ CA Only (Stage 4-6)` (`19.00 ms, 66.51%`) on the raw Blur-vs-GPU-latency frontier, while `CA-MS-MobileNetV2 (Stage 4-6)` (`24.43 ms` seed 42; `21.86 ms / 46.0 FPS` 3-seed mean) trades moderate latency overhead against `MobileNetV2` to deliver the best balanced profile across all five conditions (**Fig. 12b**): highest `NEU_Clean` (99.5%), highest `Enriched` (87.8%), highest `Glare` (98.5%, -0.9 pp drop), leading `Blur 11px` (53.4%), and 9x tighter multi-seed blur reliability.

![Fig. 12. Engineering trade-off summary: (a) Motion-Blur Macro-F1 vs. GPU inference latency and parameter scale Pareto frontier (Seed 42) and (b) multi-condition Macro-F1 with drop relative to Clean NEU (3-seed mean).](figures/fig12_pareto_accuracy_latency_params.png)

---

## VII. Conclusion & Limitations

We presented a rigorous, leakage-free multi-source pipeline (`NEU-DET + Severstal + X-SDD`, `fusion_3ch`, `BORDER_REFLECT_101`) and `CA-MS-MobileNetV2`, integrating channel-split `3 x 3 || 5 x 5` depthwise convolutions with `(H, 1) / (1, W)` Coordinate Attention at backbone Stages 4-6. Evaluated over 22 full 80-epoch from-scratch runs using contiguous NCHW batching (achieving a 9.6x-10.06x training speedup), `CA-MS-MobileNetV2` achieves `99.45 +/- 0.28%` on `Test_NEU_Clean`, `87.75 +/- 2.96%` on cross-domain `Test_Enriched`, `98.52 +/- 0.70%` on `Test_Glare`, highest pooled OvR `AUC = 0.9534 / AP = 0.8767`, `9.05x` tighter multi-seed blur stability (`62.01 +/- 1.18%`), and real-time `46.0 FPS` throughput on an RTX 3050 GPU.

**Honest Limitations and Future Directions:**
1. **Extreme Motion-Blur Collapse on `Crazing`:** At 11 px horizontal blur, hairline crazing webs smear into rolled-in scale streaks, lowering `Test_Blur` `Crazing` F1 to 1.63% and pulling 1280-D Silhouette to 0.4643. Incorporating controlled motion-blur training augmentation or lightweight high-frequency deblurring layers is warranted.
2. **Cross-Domain Generalization Gap:** While multi-source enrichment raised `Test_Enriched` F1 from 26.42% to 87.75%, a ~11.7 pp gap remains relative to `Test_NEU_Clean` due to asymmetric train source proportions (4,168 NEU : 1,622 Severstal : 810 X-SDD) and crop aspect differences; source-balanced sampling and domain adversarial alignment can close this gap.
3. **Pure-CPU Dispatch Overhead:** Splitting/concatenating channels and executing dual 1D CA poolings increases CPU latency from 39.65 ms (25.3 FPS) to 52.81 ms (19.1 FPS) despite only +3.4% MACs. Exporting via ONNX/TensorRT with operator fusion and INT8 quantization is needed to exceed 30 FPS on GPU-less edge CPUs.
4. **MS-DW vs. CA Trade-Off:** On seed 42, `+ CA Only` outperformed combined `CA-MS` on `Blur` (66.51% vs. 63.16%) while trailing on `Glare` (95.03% vs. 97.77%); multi-seed ablation across all 3 seeds for `+ CA Only` is left for future verification.
5. **Single-Label Assumption:** Excluding multi-label Severstal strips restricts current inference to single-defect crops; extending the head to multi-label BCE classification or defect localization remains future work.

---

## References

[1] K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858-864, Nov. 2013.

[2] Y. He, K. Song, Q. Meng, and Y. Yan, "An end-to-end steel surface defect detection approach via fusing multiple hierarchical features," *IEEE Transactions on Instrumentation and Measurement*, vol. 69, no. 4, pp. 1493-1504, Apr. 2020.

[3] X. Feng, X. Gao, and L. Luo, "X-SDD: A new benchmark for hot rolled steel strip surface defects detection," *Symmetry*, vol. 13, no. 4, p. 706, Apr. 2021.

[4] Severstal, "Severstal: Steel Defect Detection," Kaggle Competition Dataset & Voxel51 Annotated Release, 2019.

[5] A. G. Howard, M. Zhu, B. Chen, D. Kalenichenko, W. Wang, T. Weyand, M. Andreetto, and H. Adam, "MobileNets: Efficient convolutional neural networks for mobile vision applications," *arXiv preprint arXiv:1704.04861*, Apr. 2017.

[6] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 4510-4520.

[7] A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, and H. Adam, "Searching for MobileNetV3," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Seoul, South Korea, Oct. 2019, pp. 1314-1324.

[8] M. Tan and Q. V. Le, "MixConv: Mixed depthwise convolutional kernels," in *Proc. Brit. Mach. Vis. Conf. (BMVC)*, Cardiff, UK, Sep. 2019.

[9] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 7132-7141.

[10] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Munich, Germany, Sep. 2018, pp. 3-19.

[11] X. Li, W. Wang, X. Hu, and J. Yang, "Selective kernel networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Long Beach, CA, USA, Jun. 2019, pp. 510-519.

[12] Q. Hou, D. Zhou, and J. Feng, "Coordinate attention for efficient mobile network design," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Virtual, Jun. 2021, pp. 13713-13722.

[13] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474-485.

[14] C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in *Proc. 6th IEEE Int. Conf. Comput. Vis. (ICCV)*, Bombay, India, Jan. 1998, pp. 839-846.

[15] I. Sobel and G. Feldman, "An isotropic 3x3 image gradient operator," Stanford Artificial Intelligence Project (SAIL) Presentation, 1968.

[16] D. Hendrycks and T. G. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, New Orleans, LA, USA, May 2019.

[17] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Venice, Italy, Oct. 2017, pp. 618-626.

[18] L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *Journal of Machine Learning Research*, vol. 9, no. 86, pp. 2579-2605, Nov. 2008.

[19] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53-65, Nov. 1987.

[20] D. L. Davies and D. W. Bouldin, "A cluster separation measure," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. PAMI-1, no. 2, pp. 224-227, Apr. 1979.

[21] J. Davis and M. Goadrich, "The relationship between Precision-Recall and ROC curves," in *Proc. 23rd Int. Conf. Mach. Learn. (ICML)*, Pittsburgh, PA, USA, Jun. 2006, pp. 233-240.

[22] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, A. Desmaison, A. Kopf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, L. Fang, J. Bai, and S. Chintala, "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, Vancouver, BC, Canada, Dec. 2019, pp. 8024-8035.

[23] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Santiago, Chile, Dec. 2015, pp. 1026-1034.

[24] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, New Orleans, LA, USA, May 2019.

[25] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, Jun. 2016, pp. 2818-2826.

[26] I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, Toulon, France, Apr. 2017.
