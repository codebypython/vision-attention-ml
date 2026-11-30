# DESIGN.md — CA-MS-MobileNetV2 Academic Editorial Design System

## 1. Design Philosophy & Single Source of Truth

This document is the authoritative visual specification for all web interfaces, interactive paper viewers, and IEEE figure styling in the **CA-MS-MobileNetV2 Hot-Rolled Steel Surface Micro-Defect Classification** project. All CSS custom properties in `reports/ieee_viewer/index.html` and publication plot palettes must derive strictly from `tokens.json`.

- **Active Preset:** **Academic Editorial Light** (default Light Mode on warm paper surface `#FAFAF9`, with accessible Dark Mode toggle via `[data-theme="dark"]`).
- **Core Objective:** High readability across dense technical tables, equations, and 600-DPI diagnostic figures with zero visual noise or AI UI slop.

---

## 2. Color Tokens (`tokens.json`)

### 2.1 Light Mode (Default)

| Token Name | Hex Value | Usage |
| :--- | :--- | :--- |
| `bgBase` | `#FAFAF9` | Page warm-paper background |
| `bgSurface` | `#FFFFFF` | Cards, table surfaces, figure frames, modal surface |
| `bgCanvas` | `#F4F4F5` | Secondary panels, filter pills, zebra table stripes, code blocks |
| `bgAccentSubtle` | `#EFF6FF` | Active tab/nav tint and informational callouts |
| `bgProposedSubtle` | `#FEF2F2` | Highlight row tint for proposed `CA-MS-MobileNetV2` |
| `textPrimary` | `#18181B` | Primary headings, body prose, primary metrics |
| `textSecondary` | `#3F3F46` | Section summaries, table cells, figure captions |
| `textMuted` | `#64748B` | Metadata labels, axis annotations, timestamps |
| `borderSubtle` | `#E4E4E7` | Hairline 1px structural dividers and card borders |
| `borderStrong` | `#CBD5E1` | Grid lines, table headers, input borders |
| `accentPrimary` | `#1D4ED8` | Primary interactive links, active buttons, focus ring |
| `semantic.proposed` | `#B91C1C` | `CA-MS-MobileNetV2` IEEE crimson identifier |
| `semantic.baseline` | `#0072B2` | `MobileNetV2` Okabe-Ito blue identifier |
| `semantic.cbam` | `#D55E00` | `CBAM-MobileNetV2` Okabe-Ito vermilion identifier |
| `semantic.success` | `#009E73` | Verified checks and pass badges |

### 2.2 Dark Mode (Optional Toggle)

| Token Name | Hex Value | Usage |
| :--- | :--- | :--- |
| `bgBase` | `#121214` | Dark slate page background |
| `bgSurface` | `#1A1A1F` | Elevated card, table, and modal surface |
| `bgCanvas` | `#16161A` | Recessed controls, zebra rows, code containers |
| `bgAccentSubtle` | `#172554` | Active filter pill and callout surface |
| `bgProposedSubtle` | `#2A1517` | Highlighted proposed-model row tint |
| `textPrimary` | `#F4F4F6` | High-contrast off-white headings and values |
| `textSecondary` | `#CBD5E1` | Readable prose and table body |
| `textMuted` | `#94A3B8` | Secondary labels and captions |
| `borderSubtle` | `#2E2E38` | Hairline 1px dark borders |
| `borderStrong` | `#3F3F46` | Input outlines and table dividers |
| `accentPrimary` | `#60A5FA` | Accessible sky-blue interactive accent |
| `semantic.proposed` | `#F87171` | High-contrast crimson accent for dark mode |
| `semantic.baseline` | `#38BDF8` | High-contrast blue accent for dark mode |
| `semantic.cbam` | `#FB923C` | High-contrast amber accent for dark mode |
| `semantic.success` | `#34D399` | High-contrast pass indicator |

---

## 3. Typography & Numeric Discipline

- **Prose Sans:** `Inter, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif` (reading measure `65ch - 75ch`, body size `16px`, line height `1.65`).
- **Paper / IEEE Serif:** `'Times New Roman', Georgia, Cambria, serif` for manuscript title block, abstract lead-in, and IEEE figure captions.
- **Technical Mono:** `'JetBrains Mono', Consolas, 'Courier New', monospace` for model identifiers, hyperparameters, and SHA/checkpoint digests.
- **Tabular Numerals:** All data tables (`Tables I-V`) and metric cards enforce `font-variant-numeric: tabular-nums` so columns of `Mean +/- Std` values align cleanly.

---

## 4. Spacing, Elevation & Layout Rules

- **Spacing Scale:** Strictly quantized to `4px / 8px / 12px / 16px / 24px / 32px / 48px`.
- **Elevation:** Flat 1px structural borders (`borderSubtle`) with subtle paper elevation (`0 1px 2px rgba(24, 24, 27, 0.05)`). No blurred glass backdrops over reading surfaces and no neon box-shadows.
- **Responsive Breakpoints:** Verified without horizontal page overflow (`scrollWidth <= innerWidth`) at both `1440x900` (Desktop) and `390x844` (Mobile). Wide tables use dedicated `.table-scroll` (`overflow-x: auto`) wrappers rather than breaking page geometry.

---

## 5. Anti-Slop Guardrails & Functional Boundaries

1. **Zero Rogue Hex:** No inline `#xxxxxx` values in CSS rules or JS components outside `:root` and `[data-theme="dark"]` token declarations.
2. **Zero AI UI Slop:** No rainbow or neon gradients, no decorative 3D badges, no marketing fluff, and zero decorative emojis anywhere in prose, tables, logs, or UI controls.
3. **Functional 1.5px Stroke Icons Only:** All UI action buttons (Search, Filter, Theme Toggle, Zoom, Close, Download, Retry) use crisp inline SVG icons with `stroke-width="1.5"` (`16px - 20px`) paired with explicit `aria-label` or visible text labels.
4. **Mandatory 4 Boundary States:**
   - **Loading:** Proportion-matched skeleton placeholders (`aria-busy="true"`) during image/page preview loading.
   - **Empty + CTA:** Clean empty state panel when figure search/filter matches zero items, including a one-click `Reset Filters` action.
   - **Error + Retry:** Graceful `<img>` error fallback panel with a working `Retry Image` button that busts/reloads the asset.
   - **Overflow:** Long checkpoint filenames, table cells, and URLs wrap cleanly (`min-width: 0`, `overflow-wrap: anywhere`) or scroll safely inside bounded containers.
5. **Accessibility (WCAG 2.1 AA):**
   - Semantic landmarks (`<header>`, `<nav aria-label="...">`, `<main>`, `<section>`, `<footer>`).
   - Figure lightbox and page zoom modals use native `<dialog>` / `role="dialog"` with `aria-modal="true"`, `Esc` key dismissal, backdrop click close, focus trapping inside the active dialog, and focus restoration to the triggering button on close.
   - Visible `:focus-visible` outline (`2px solid var(--accent-primary)` with `2px` offset) across all interactive controls.
