"""Reproducible Kaggle data preparation, evaluation and six-section HTML report."""
from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

from src.datasets.steel_dataset import build_dataloaders, SteelDefectDataset, _make_dataloader
from src.datasets.transforms import CLASS_NAMES, rotate_and_flip_reflect
from src.engine.stress_generator import generate_stress_sets
from src.engine.trainer import run_experiment
from src.evaluation.gradcam import GradCAM, overlay_cam_on_gray
from src.evaluation.metrics import evaluate_checkpoint, aggregate_seed_results, load_model_from_checkpoint

ROI_URL = 'https://github.com/codebypython/vision-attention-ml/releases/download/v1.0.0/roi224-v1.0.0.zip'


def save_json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=convert), encoding='utf-8')


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if not (destination / info.filename).resolve().is_relative_to(destination):
                raise ValueError(f'Unsafe ZIP member: {info.filename}')
        z.extractall(destination)


def prepare_data(project, data_path='', auto_download=True):
    """Keep locked CSV bytes unchanged; materialize only missing derived images."""
    from src.datasets.roi_extractor import _AUG_CATALOG, _generate_figures_and_verify_sheet
    project = Path(project).resolve()
    if data_path:
        source = Path(data_path)
    else:
        inputs = Path('/kaggle/input')
        archives = sorted(inputs.rglob('roi224-v1.0.0.zip')) if inputs.exists() else []
        roots = sorted(p.parents[3] for p in inputs.rglob('MANIFEST_LOCK.json')
                       if p.parent.name == 'manifests' and (p.parents[1] / 'roi_224').is_dir()) if inputs.exists() else []
        candidates = archives or roots
        if len(candidates) > 1:
            raise ValueError(f'Multiple datasets; set DATA_PATH explicitly: {candidates}')
        source = candidates[0] if candidates else None
    if source is None:
        if not auto_download:
            raise FileNotFoundError('Attach roi224-v1.0.0.zip or enable AUTO_DOWNLOAD and Internet.')
        source = project / 'roi224-v1.0.0.zip'
        urllib.request.urlretrieve(ROI_URL, source)
    if source.is_file():
        if source.name != 'roi224-v1.0.0.zip':
            raise ValueError('Expected roi224-v1.0.0.zip')
        safe_extract(source, project)
    else:
        # Accept an attached dataset root, including an extra Kaggle folder level.
        matches = list(source.rglob('data/processed/manifests/MANIFEST_LOCK.json'))
        if (source / 'data/processed/manifests/MANIFEST_LOCK.json').exists():
            matches = [source / 'data/processed/manifests/MANIFEST_LOCK.json']
        if len(matches) != 1:
            raise ValueError(f'Cannot identify one dataset root in {source}')
        source_root = matches[0].parents[3]
        if source_root != project:
            shutil.copytree(source_root / 'data', project / 'data', dirs_exist_ok=True)
    manifest = project / 'data/processed/manifests'
    lock = json.loads((manifest / 'MANIFEST_LOCK.json').read_text())
    for rel, meta in lock['files'].items():
        if rel.startswith('data/stress_test/'):
            continue  # The release locks these derived CSVs but omits them from the ZIP.
        if hashlib.sha256((project / rel).read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError(f'Locked manifest changed: {rel}')
    frames = {p.stem: pd.read_csv(p) for p in manifest.glob('*.csv')}
    raw = frames['train_raw'].set_index('origin_id')
    catalog = {tag: (angle, fh, fv) for tag, angle, fh, fv in _AUG_CATALOG}
    for split in ('train_aug', 'train_neu_aug'):
        for row in frames[split].itertuples(index=False):
            dst = project / row.filepath
            if dst.exists():
                continue
            if row.aug_tag not in catalog:
                raise FileNotFoundError(f'Missing original or unknown augmentation: {row.filepath}')
            gray = cv2.imread(str(project / raw.loc[row.origin_id, 'filepath']), 0)
            angle, fh, fv = catalog[row.aug_tag]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(dst), rotate_and_flip_reflect(gray, angle, fh, fv)):
                raise IOError(dst)
    stress = project / 'data/stress_test'
    names = ('test_blur_7px', 'test_blur_11px', 'test_blur', 'test_glare')
    missing_stress = any(not (stress / f'{name}.csv').exists() for name in names)
    if not missing_stress:
        missing_stress = any(not (project / str(fp)).is_file()
                             for name in names
                             for fp in pd.read_csv(stress / f'{name}.csv')['filepath'])
    if missing_stress:
        previous_cwd = Path.cwd()
        try:
            os.chdir(project)
            generated = generate_stress_sets(manifest / 'test_neu_clean.csv', Path('data/stress_test'), seed=42)
        finally:
            os.chdir(previous_cwd)
        # Locked release CSVs use CRLF. Match the original hash on Linux too,
        # without changing records or rewriting MANIFEST_LOCK.json.
        for relative in generated.values():
            path = project / relative
            expected = lock['files'][relative.as_posix()]['sha256']
            lf = path.read_bytes().replace(b'\r\n', b'\n')
            candidates = (lf, lf.replace(b'\n', b'\r\n'))
            matching = next((b for b in candidates if hashlib.sha256(b).hexdigest() == expected), None)
            if matching is None:
                raise ValueError(f'Regenerated stress records differ from locked release: {relative}')
            path.write_bytes(matching)
    all_raw = pd.concat([frames[k] for k in ('train_raw', 'val', 'test_neu_clean', 'test_enriched')])
    _generate_figures_and_verify_sheet(project, all_raw, frames)
    # Run the actual repository CLI, including hash, leakage, image and stress checks.
    result = subprocess.run([sys.executable, '-m', 'src.datasets.roi_extractor', '--verify',
                             '--project-root', str(project)], cwd=project, check=True,
                            capture_output=True, text=True)
    print(result.stdout)
    (project / 'verify.log').write_text(result.stdout, encoding='utf-8')
    return manifest


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def export_figures(result, history, loaders, output):
    seed = result['seed']
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for key in ('train_loss', 'val_loss'):
        axes[0].plot(range(1, len(history[key])+1), history[key], label=key)
    for key in ('train_acc', 'val_acc', 'val_f1'):
        axes[1].plot(range(1, len(history[key])+1), history[key], label=key)
    axes[2].plot(range(1, len(history['lrs'])+1), history['lrs'], label='LR')
    for ax in axes:
        ax.legend(); ax.set_xlabel('Epoch')
    save_figure(fig, figures / f'learning_seed{seed}.png')
    for split, metrics in result['splits'].items():
        cm = metrics['confusion_matrix']
        for suffix, matrix in [('', cm), ('_normalized', metrics['confusion_matrix_normalized'])]:
            pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
                output / f'resnet18_seed{seed}_{split}_confusion{suffix}.csv')
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(metrics['confusion_matrix_normalized'], vmin=0, vmax=1, cmap='Blues')
        for i in range(6):
            for j in range(6):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center')
        ax.set(xticks=range(6), yticks=range(6), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
               xlabel='Predicted', ylabel='True', title=f'{split} / seed {seed}')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        save_figure(fig, figures / f'confusion_seed{seed}_{split}.png')
    clean = result['splits']['test_neu_clean']
    embeddings = clean['embeddings']
    if embeddings.shape[1] != 512:
        raise ValueError(f'Expected native 512-D embeddings, got {embeddings.shape}')
    np.savez_compressed(output / f'resnet18_seed{seed}_embeddings.npz',
                        embeddings=embeddings, labels=clean['labels'])
    xy = TSNE(n_components=2, random_state=seed, init='pca', learning_rate='auto',
              perplexity=min(30, len(embeddings)-1)).fit_transform(embeddings)
    pd.DataFrame({'x': xy[:, 0], 'y': xy[:, 1], 'label': clean['labels']}).to_csv(
        output / f'resnet18_seed{seed}_tsne.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    for idx, name in enumerate(CLASS_NAMES):
        mask = clean['labels'] == idx
        ax.scatter(xy[mask, 0], xy[mask, 1], s=12, label=name)
    ax.legend(); ax.set_title(f't-SNE from 512-D / seed {seed}')
    save_figure(fig, figures / f'tsne_seed{seed}.png')
    model, ckpt = load_model_from_checkpoint(result['checkpoint_path'])
    dataset = loaders['test_neu_clean'].dataset
    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    with GradCAM(model, target_layer=getattr(model, 'conv_head', model.layer4[-1])) as cam:
        for label, name in enumerate(CLASS_NAMES):
            idx = dataset.labels.index(label)
            tensor, _ = dataset[idx]
            heatmap, prediction, _ = cam.generate(tensor, target_class=label)
            gray = tensor[0].numpy() * ckpt['norm_std'][0] + ckpt['norm_mean'][0]
            axes[0, label].imshow(gray, cmap='gray', vmin=0, vmax=1)
            axes[0, label].set_title(name)
            axes[1, label].imshow(overlay_cam_on_gray(gray, heatmap))
            axes[1, label].set_title(f'Pred: {CLASS_NAMES[prediction]}')
            axes[0, label].axis('off'); axes[1, label].axis('off')
    save_figure(fig, figures / f'gradcam_seed{seed}.png')


def write_report(output, cfg, results, summary):
    """Self-contained HTML matching the six sections of the supplied B0 notebook."""
    output = Path(output)
    def table(rows):
        return pd.DataFrame(rows).to_html(index=False, escape=True)
    def images(pattern):
        return ''.join('<figure><figcaption>' + html.escape(p.stem) + '</figcaption><img src="data:image/png;base64,'
                       + base64.b64encode(p.read_bytes()).decode() + '"></figure>'
                       for p in sorted((output / 'figures').glob(pattern)))
    body = '<h1>Thực nghiệm ResNet-18</h1><h2>1. Cấu hình huấn luyện</h2>'
    body += '<p>Train from scratch: weights=None. AdamW. Warmup + cosine. Chọn checkpoint theo validation.</p>'
    body += table([{'Tham số': k, 'Giá trị': str(v)} for k, v in cfg.items()])
    body += '<h2>2. Mốc học và checkpoint theo validation</h2>'
    body += table([{'Seed': r['seed'], 'Epoch chọn': r['best_epoch'],
                    'Val Macro-F1 (%)': 100*r['val_macro_f1_ckpt']} for r in results])
    body += images('learning*')
    body += '<h2>3. Ma trận nhầm lẫn theo seed</h2><p>Hàng: nhãn thật; cột: dự đoán. Số đếm trong ô, màu chuẩn hóa theo hàng.</p>' + images('confusion*')
    body += '<h2>4. Chỉ số đánh giá</h2><p>Mean ± sample std (ddof=1), đơn vị %. Blur gộp hai biến thể của cùng 360 ảnh.</p>'
    body += table([{'Split': split, 'Seeds': s['num_seeds'], **{
        k: f"{s[k+'_mean']:.2f} ± {s[k+'_std']:.2f}" for k in
        ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')}} for split, s in summary.items()])
    body += '<h3>Độ phức tạp và tốc độ</h3><p>THOP trả về GMACs; tên khóa flops_g được giữ để tương thích repo. Latency batch=1.</p>'
    body += table([{'Seed': r['seed'], 'Params (M)': r['params_m'], 'GMACs': r['flops_g'],
                    'Checkpoint (MiB)': r['file_size_mb'], 'CPU (ms)': r['cpu_latency_ms'],
                    'GPU (ms)': r['gpu_latency_ms']} for r in results])
    body += '<h3>Chỉ số theo lớp</h3>' + pd.read_csv(output / 'per_class.csv').to_html(index=False)
    comparison = []
    for split, s in summary.items():
        comparison.append({'Split': split, 'ResNet-18 Macro-F1 (%)': f"{s['macro_f1_mean']:.2f} ± {s['macro_f1_std']:.2f}",
                           'EfficientNet-B0 Macro-F1 (%)': '', 'Nguồn B0 / GPU': ''})
    pd.DataFrame(comparison).to_csv(output / 'doi_chieu_EfficientNetB0.csv', index=False)
    body += '<h3>Form đối chiếu Bao_cao_EfficientNetB0.html</h3><p>Điền số liệu B0 thực tế, cùng split và đủ 3 seed. Chưa có số liệu B0 được cung cấp.</p>' + table(comparison)
    body += '<h2>5. Trực quan hóa</h2><p>Grad-CAM: layer4[-1], mục tiêu là nhãn thật. t-SNE: đặc trưng 512-D trước dropout/FC.</p>' + images('gradcam*') + images('tsne*')
    body += '<h2>6. Nhận xét và giới hạn</h2><p>Ba seed dùng cùng split; độ lệch chuẩn phản ánh biến động huấn luyện. Enriched không phải nguồn hoàn toàn chưa xuất hiện trong train. Grad-CAM và t-SNE chỉ hỗ trợ định tính. Chỉ so latency khi cùng thiết bị và giao thức đo. Không suy ra kết quả B0 từ kết quả ResNet-18.</p>'
    document = '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Báo cáo ResNet-18</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#172033}table{border-collapse:collapse;font-size:14px}td,th{padding:8px;border:1px solid #ccd}img{max-width:100%}h2{margin-top:40px}figure{margin:20px 0}</style><body>' + body + '</body></html>'
    (output / 'Bao_cao_ResNet18.html').write_text(document, encoding='utf-8')


def run_pipeline(cfg, output, model_name='resnet18'):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'config.json', {**cfg, 'model_name': model_name})
    save_json(output / 'environment.json', {'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})
    results = []
    per_class = []
    for seed in cfg['seeds']:
        save_json(output / 'run_status.json', {'state': 'RUNNING', 'seed': seed})
        trained = run_experiment(model_name, seed, cfg, str(output))
        loaders, _ = build_dataloaders(cfg['manifest_dir'], cfg['batch_size'], cfg['num_workers'],
                                      input_mode=cfg['input_mode'], seed=seed, norm_stats=trained['norm_stats'])
        # Evaluation needs no training cache. Preserve checkpoint normalization.
        del loaders['train']
        stress = Path(cfg['manifest_dir']).parents[1] / 'stress_test'
        for name in ('test_blur_7px', 'test_blur_11px'):
            ds = SteelDefectDataset(stress / f'{name}.csv', input_mode=cfg['input_mode'],
                                    norm_mean=trained['norm_stats']['mean'], norm_std=trained['norm_stats']['std'])
            loaders[name] = _make_dataloader(ds, cfg['batch_size'], 0, False, False, seed)
        result = evaluate_checkpoint(trained['checkpoint_path'], loaders)
        export_figures(result, trained['history'], loaders, output)
        for split, metrics in result['splits'].items():
            for name in CLASS_NAMES:
                per_class.append({'seed': seed, 'split': split, 'class': name,
                                  **{k: metrics['per_class_' + k][name] for k in ('precision', 'recall', 'f1')}})
        # Arrays have separate NPZ/CSV artifacts; JSON remains compact and reviewable.
        compact = {**result, 'splits': {k: {m: v for m, v in val.items()
                   if m not in ('embeddings', 'logits', 'preds', 'labels')} for k, val in result['splits'].items()}}
        save_json(output / f'{model_name}_seed{seed}_metrics.json', compact)
        results.append(compact)
        del loaders, result
    summary = {split: aggregate_seed_results(results, split) for split in results[0]['splits']}
    save_json(output / 'summary.json', summary)
    pd.DataFrame(per_class).to_csv(output / 'per_class.csv', index=False)
    write_report(output, cfg, results, summary)
    save_json(output / 'run_status.json', {'state': 'COMPLETE', 'seeds': cfg['seeds'], 'epochs': cfg['epochs']})
    return results, summary
