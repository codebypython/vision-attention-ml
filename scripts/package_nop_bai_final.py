"""Assemble the complete dual_branch_bone_age-grade submission directory Nop_Bai_Final/Nhom_6/."""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _copy_tree_clean(src: Path, dst: Path) -> int:
    count = 0
    if dst.exists():
        shutil.rmtree(dst)
    for p in src.rglob("*"):
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = p.relative_to(src)
        target = dst / rel
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            count += 1
    return count


def main() -> None:
    sub_root = PROJECT_ROOT / "Nop_Bai_Final/Nhom_6"
    rep_dir = sub_root / "Report Final"
    paper_dir = sub_root / "Paper Tham Khảo"
    src_dir = sub_root / "Source Code"

    rep_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    # 1. Report Final
    docx_src = PROJECT_ROOT / "reports/ML_report_final.docx"
    if not docx_src.is_file():
        raise FileNotFoundError(f"Missing report deliverable: {docx_src}")
    shutil.copy2(docx_src, rep_dir / "ML_report_final.docx")
    pdf_src = PROJECT_ROOT / "reports/ML_report_final.pdf"
    if pdf_src.is_file():
        shutil.copy2(pdf_src, rep_dir / "ML_report_final.pdf")
    else:
        print(f"[WARN] Optional PDF not yet exported via Word GUI: {pdf_src}")

    # 2. Verify 9 reference PDFs
    pdfs = sorted(paper_dir.glob("*.pdf"))
    if len(pdfs) < 9:
        raise RuntimeError(f"Expected 9 PDFs in {paper_dir}, found {len(pdfs)}")

    # 3. Source Code tree
    n_src = _copy_tree_clean(PROJECT_ROOT / "src", src_dir / "src")
    (src_dir / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "configs/default.yaml", src_dir / "configs/default.yaml")
    n_scripts = _copy_tree_clean(PROJECT_ROOT / "scripts", src_dir / "scripts")

    nb_dst = src_dir / "notebooks"
    nb_dst.mkdir(parents=True, exist_ok=True)
    for nb in (
        PROJECT_ROOT / "submission_drive/01_Train_4Models_Pipeline.ipynb",
        PROJECT_ROOT / "submission_drive/02_Demo_4Models_Inspect.ipynb",
        PROJECT_ROOT / "notebooks/03_Kaggle_CAMS_V2_Experiment.ipynb",
        PROJECT_ROOT / "notebooks/04_Kaggle_Unified_4Model_Benchmark.ipynb",
    ):
        if nb.is_file():
            shutil.copy2(nb, nb_dst / nb.name)

    res_dst = src_dir / "results"
    res_dst.mkdir(parents=True, exist_ok=True)
    for f in (PROJECT_ROOT / "reports/unified_4models").glob("unified_*.csv"):
        shutil.copy2(f, res_dst / f.name)
    for f in (PROJECT_ROOT / "reports/unified_4models").glob("unified_*.md"):
        shutil.copy2(f, res_dst / f.name)
    for f in (PROJECT_ROOT / "reports/unified_4models").glob("unified_*.json"):
        shutil.copy2(f, res_dst / f.name)
    evo_json = PROJECT_ROOT / "reports/unified_4models/evolution_before_after.json"
    if evo_json.is_file():
        shutil.copy2(evo_json, res_dst / evo_json.name)
    _copy_tree_clean(PROJECT_ROOT / "reports/unified_4models/figures", res_dst / "figures")
    _copy_tree_clean(PROJECT_ROOT / "reports/unified_4models/deep_analysis", res_dst / "deep_analysis")
    _copy_tree_clean(PROJECT_ROOT / "reports/unified_4models/deep_figures", res_dst / "deep_figures")

    _copy_tree_clean(PROJECT_ROOT / "submission_drive/checkpoints_demo", src_dir / "checkpoints_demo")
    _copy_tree_clean(PROJECT_ROOT / "submission_drive/sample_images", src_dir / "sample_images")

    (src_dir / "Link_Dataset.txt").write_text(
        "\n".join([
            "# Dữ liệu & Kho lưu trữ Độc lập — Nhóm 6 (Học máy và Ứng dụng)",
            "",
            "[Bộ dữ liệu chuẩn hóa roi224-v1.0.0 (NEU-DET + Severstal + X-SDD, SHA256 Lock)]",
            "https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0",
            "",
            "[1. Nguyễn Trung Kiên (23T_Nhat1) — CA-MS-MobileNetV2 v2 (V2-D + Ablation) & Unified Benchmark]",
            "https://github.com/codebypython/vision-attention-ml/tree/feat/ca-ms-v2",
            "",
            "[2. Phan Thị Như Ngọc (23T_Nhat1) — CA-ResNet-18]",
            "https://github.com/nhungoc16005/resnet18_steel_results/tree/main",
            "https://github.com/nhungoc16005/resnet18_steel_results/releases/tag/ca-resnet18-v1.0.0",
            "",
            "[3. Nguyễn Thanh Huyền (23T_Nhat2) — MSF-EfficientNet-B0 V5]",
            "https://github.com/Chizk23/efficientnet_b0_results/tree/msf-v5-results",
            "",
            "[4. Lê Nguyễn Châu Anh (23T_Nhat2) — MobileViT-S V9 Clean]",
            "https://github.com/lemonsodacute/mobilevit_s_steel_results/tree/main",
        ]) + "\n",
        encoding="utf-8",
    )

    (src_dir / "requirements.txt").write_text(
        "\n".join([
            "torch>=2.5.0",
            "torchvision>=0.20.0",
            "timm>=1.0.30",
            "numpy>=1.26.0",
            "pandas>=2.2.0",
            "scikit-learn>=1.5.0",
            "scipy>=1.14.0",
            "opencv-python-headless>=4.10.0",
            "matplotlib>=3.9.0",
            "seaborn>=0.13.0",
            "thop>=0.1.1",
            "PyYAML>=6.0.1",
            "Pillow>=10.4.0",
            "python-docx>=1.2.0",
        ]) + "\n",
        encoding="utf-8",
    )

    (src_dir / "README.md").write_text(
        "\n".join([
            "# Hồ sơ Nộp bài Đồ án Học máy và Ứng dụng — Nhóm 6",
            "",
            "## Cấu trúc Thư mục Nộp bài",
            "- `Report Final/`: Chứa `ML_report_final.docx` và `ML_report_final.pdf` (xuất từ Microsoft Word với công thức OMML và mục lục/danh mục tự động).",
            "- `Paper Tham Khảo/`: 9 bài báo gốc định dạng PDF (ResNet, MobileNetV2, EfficientNet, MobileViT, CBAM, Coordinate Attention, RepVGG, BlurPool, Grad-CAM).",
            "- `Source Code/`: Mã nguồn (`src/`, `configs/`, `scripts/`), 4 notebook (`01_Train_4Models_Pipeline.ipynb` & `02_Demo_4Models_Inspect.ipynb` đã chạy sẵn đầu ra), bảng số liệu & biểu đồ 600-DPI (`results/`), 4 checkpoint seed 42 (`checkpoints_demo/`) và 6 ảnh mẫu (`sample_images/`).",
            "",
            "## Hướng dẫn Chạy Demo Nhanh",
            "1. Cài đặt phụ thuộc: `pip install -r requirements.txt`",
            "2. Mở `notebooks/02_Demo_4Models_Inspect.ipynb` và nhấn **Run All** để kiểm tra dự đoán + bản đồ Grad-CAM của cả 4 mô hình trên 6 ảnh mẫu.",
        ]) + "\n",
        encoding="utf-8",
    )

    print(
        f"PACKAGED_OK: src={n_src}, scripts={n_scripts}, papers={len(pdfs)}, "
        f"ckpts={len(list((src_dir / 'checkpoints_demo').glob('*.pth')))}, "
        f"samples={len(list((src_dir / 'sample_images').glob('*.png')))}"
    )


if __name__ == "__main__":
    main()
