"""Build an offline-capable notebook embedding the current repository implementation."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def _build_one(model_name: str, output_folder: str, notebook_filename: str, payload: str, digest: str):
    cells = []
    def add(kind, source):
        cell = {'cell_type': kind, 'metadata': {}, 'id': f'cell-{len(cells):02}',
                'source': source.strip().splitlines(keepends=True)}
        if kind == 'code': cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    title = 'CA-ResNet-18 (Coordinate Attention + Layer3/4 Fusion + DropPath)' if model_name == 'ca_resnet18' else 'ResNet-18'
    add('markdown', f'''# {title} — Kaggle và báo cáo thực nghiệm
Train from Scratch (`weights=None`), AdamW, fusion_3ch, 80 epochs × [42, 123, 2026].

**Run All:** bật GPU, Add Input ZIP `roi224-v1.0.0.zip` hoặc bật Internet để tải release.
Notebook nhúng mã nguồn repo đã tích hợp, không phụ thuộc nhánh GitHub đã push.
Nếu thiếu thư viện phụ trợ, cell đầu sẽ cài chúng (cần Internet). Không thay torch/torchvision.
Mỗi seed xuất best checkpoint, history JSON, metrics JSON, confusion CSV/PNG, Grad-CAM và t-SNE.
''')
    add('code', '''import os, sys, subprocess, importlib.util
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
required = {'yaml':'pyyaml', 'cv2':'opencv-python-headless', 'sklearn':'scikit-learn',
            'pandas':'pandas', 'matplotlib':'matplotlib', 'seaborn':'seaborn',
            'thop':'thop', 'datasets':'datasets', 'huggingface_hub':'huggingface_hub'}
missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)
import torch, torchvision
print('Torch:', torch.__version__, 'Torchvision:', torchvision.__version__)
''')
    add('markdown', '## 1. Cấu hình\nGiữ cấu hình chuẩn để đối chiếu công bằng. `DATA_PATH` nhận ZIP hoặc thư mục dataset đã giải nén.')
    add('code', f'''MODEL_NAME = {model_name!r}
DATA_PATH = ''
AUTO_DOWNLOAD = True
RUN_TRAINING = True  # False: chỉ chuẩn bị và --verify dữ liệu
WORKING = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
PROJECT = WORKING / '{output_folder}_project'
OUTPUT_DIR = WORKING / '{output_folder}'
''')
    add('markdown', '## 2. Khôi phục mã nguồn repo\nSnapshot có SHA-256; có thể đọc và kiểm tra code trong project `src`.')
    add('code', f'''import base64, hashlib, io, zipfile
SUPPORT_ARCHIVE_BASE64 = {payload!r}
packed = base64.b64decode(SUPPORT_ARCHIVE_BASE64)
assert hashlib.sha256(packed).hexdigest() == {digest!r}
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(packed)) as archive:
    for member in archive.infolist():
        assert (PROJECT / member.filename).resolve().is_relative_to(PROJECT.resolve())
    archive.extractall(PROJECT)
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)
import yaml
from scripts.resnet18_kaggle import prepare_data, run_pipeline
CFG = yaml.safe_load((PROJECT / 'configs/default.yaml').read_text())
assert CFG['epochs'] == 80 and CFG['seeds'] == [42, 123, 2026]
assert CFG['optimizer'] == 'AdamW' and CFG['input_mode'] == 'fusion_3ch'
assert CFG['early_stopping_patience'] == 0
if MODEL_NAME == 'ca_resnet18':
    CFG['drop_path_rate'] = 0.15
print(CFG)
''')
    add('markdown', '''## 3. Dữ liệu, stress test và --verify
Tự tìm ZIP hoặc dataset đã giải nén trong `/kaggle/input`; nếu không có thì tải GitHub release.
Giữ nguyên CSV và SHA-256 lock. Dựng ảnh augment còn thiếu bằng `aug_tag`, không chia lại dữ liệu.
Stress cố định: blur 7/11 px, blur gộp, glare amplitude 0.35 / sigma 45 / seed 42.
`--verify` chạy sau khi dựng dữ liệu; thất bại sẽ dừng notebook.
''')
    add('code', '''MANIFEST_DIR = prepare_data(PROJECT, DATA_PATH, AUTO_DOWNLOAD)
CFG['manifest_dir'] = str(MANIFEST_DIR)
print('Verified:', MANIFEST_DIR)
''')
    add('markdown', '''## 4. Huấn luyện và đánh giá
Chọn best checkpoint bằng validation Macro-F1, hòa thì validation loss. Test không tham gia chọn checkpoint.
LR warmup 5 epoch rồi cosine; `get_scale()` nhận biết optimizer có cập nhật trước khi scheduler tiến bước.
Các chỉ số đánh giá dùng %, history dùng [0,1]. Normalization chỉ lấy từ train.
''')
    add('code', '''if RUN_TRAINING:
    if not torch.cuda.is_available():
        raise RuntimeError('Bật GPU trong Kaggle Session options trước khi train 3 × 80 epochs.')
    RESULTS, SUMMARY = run_pipeline(CFG, OUTPUT_DIR, model_name=MODEL_NAME)
''')
    add('markdown', '## 5. Xem báo cáo HTML và bảng đối chiếu\nHTML tự chứa hình; form CSV để điền kết quả thật.')
    add('code', '''from IPython.display import display, FileLink, HTML
if RUN_TRAINING:
    display(FileLink(str(OUTPUT_DIR / 'Bao_cao_ResNet18.html')))
    display(FileLink(str(OUTPUT_DIR / 'doi_chieu_EfficientNetB0.csv')))
    display(HTML((OUTPUT_DIR / 'Bao_cao_ResNet18.html').read_text(encoding='utf-8')))
''')
    add('markdown', '## 6. Đóng gói và lưu kết quả\nSave Version và lưu output Kaggle. ZIP chứa weights, history, metrics, summary, hình và HTML; không chứa dữ liệu train/cache.')
    add('code', '''import shutil
if RUN_TRAINING:
    shutil.copy2(PROJECT / 'verify.log', OUTPUT_DIR / 'verify.log')
    archive = shutil.make_archive(str(OUTPUT_DIR), 'zip', OUTPUT_DIR)
    display(FileLink(archive))
    print('Save Version → lưu output Kaggle:', archive)
''')
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                'language_info': {'name': 'python', 'version': '3.11'},
                'kaggle': {'accelerator': 'gpu', 'isInternetEnabled': True}}, 'nbformat': 4, 'nbformat_minor': 5}
    target = ROOT / 'notebooks' / notebook_filename
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print(target)


def build():
    buffer = io.BytesIO()
    files = sorted(ROOT.glob('src/**/*.py')) + [ROOT / 'configs/default.yaml',
                                                ROOT / 'scripts/resnet18_kaggle.py']
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    payload = base64.b64encode(buffer.getvalue()).decode()
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()
    _build_one('resnet18', 'resnet18_results', '01_Train_ResNet18_Kaggle_BaoCao.ipynb', payload, digest)
    _build_one('ca_resnet18', 'ca_resnet18_results', '01_Train_CAResNet18_Kaggle_BaoCao.ipynb', payload, digest)


if __name__ == '__main__':
    build()
