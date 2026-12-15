"""CPU smoke coverage of model, checkpoint, AMP scheduling and explanations."""
import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.factory import build_model
from src.engine import trainer
from src.evaluation.metrics import _evaluate_split, load_model_from_checkpoint
from src.evaluation.gradcam import GradCAM


@pytest.fixture(autouse=True)
def small_cpu_pool():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_forward_features_and_scratch(monkeypatch):
    import src.models.resnet18 as module
    original = module.resnet18
    calls = []
    def constructor(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(module, 'resnet18', constructor)
    model = build_model('resnet18').eval()
    with torch.no_grad():
        logits, features = model.forward_with_features(torch.randn(2, 3, 224, 224))
    assert calls[0]['weights'] is None
    assert logits.shape == (2, 6)
    assert features.shape == (2, 512)
    assert model.conv_head is model.layer4[-1]
    assert not any(k.startswith('conv_head.') for k in model.state_dict())


def test_backward_and_gradcam():
    model = build_model('resnet18').eval()
    x = torch.randn(1, 3, 64, 64)
    model(x).sum().backward()
    assert model.backbone.conv1.weight.grad is not None
    with GradCAM(model, target_layer=model.layer4[-1]) as cam:
        heat, pred, probs = cam.generate(x)
    assert heat.shape == (64, 64) and np.isfinite(heat).all()
    assert 0 <= heat.min() <= heat.max() <= 1
    assert 0 <= pred < 6 and probs.shape == (6,)
    assert not model.layer4[-1]._forward_hooks
    assert not model.layer4[-1]._backward_hooks


@pytest.mark.parametrize('scales,expected', [([8, 8], True), ([8, 16], True), ([8, 4], False)])
def test_amp_step_tracking(scales, expected):
    class FakeScaler:
        def __init__(self): self.index = 0
        def scale(self, loss): return loss
        def get_scale(self): return scales[self.index]
        def step(self, optimizer):
            if expected: optimizer.step()
        def update(self): self.index = 1
    model = nn.Linear(3, 6)
    loader = DataLoader(TensorDataset(torch.randn(2, 3), torch.tensor([0, 1])), batch_size=2)
    optimizer = torch.optim.AdamW(model.parameters())
    _, _, stepped = trainer._train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer,
                                              FakeScaler(), torch.device('cpu'), False, 0)
    assert stepped is expected


def test_training_checkpoint_metrics_and_scheduler(tmp_path, monkeypatch):
    loader = DataLoader(TensorDataset(torch.randn(6, 3, 32, 32), torch.arange(6)), batch_size=6)
    stats = {'mean': [0.5]*3, 'std': [0.2]*3}
    monkeypatch.setattr(trainer, 'build_dataloaders', lambda **kw: ({'train': loader, 'val': loader}, stats))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    cfg = {'manifest_dir': str(tmp_path), 'epochs': 2, 'warmup_epochs': 2,
           'early_stopping_patience': 0, 'dropout': 0.2}
    result = trainer.run_experiment('resnet18', 42, cfg, str(tmp_path))
    assert result['history']['lrs'] == pytest.approx([0.0005, 0.001])
    assert len(json.loads(open(result['history_path']).read())['train_loss']) == 2
    model, checkpoint = load_model_from_checkpoint(result['checkpoint_path'])
    assert checkpoint['model_kwargs'] == {'num_classes': 6, 'dropout': 0.2}
    metrics = _evaluate_split(model, loader, torch.device('cpu'), checkpoint['class_names'])
    assert metrics['embeddings'].shape == (6, 512)
    assert metrics['confusion_matrix'].shape == (6, 6)
    assert metrics['confusion_matrix'].sum() == 6
    assert np.isfinite(metrics['logits']).all()


def test_notebook_code_and_embedded_sources():
    import ast
    import base64
    import io
    import zipfile
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / 'notebooks/01_Train_ResNet18_Kaggle_BaoCao.ipynb').read_text(encoding='utf-8'))
    payload = None
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code': continue
        tree = ast.parse(''.join(cell['source']))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SUPPORT_ARCHIVE_BASE64' for t in node.targets):
                payload = ast.literal_eval(node.value)
    assert payload
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
        for name in archive.namelist():
            assert archive.read(name) == (root / name).read_bytes(), name


def test_visualizations_and_html_export(tmp_path):
    import pandas as pd
    from scripts.resnet18_kaggle import export_figures, write_report
    from src.datasets.transforms import CLASS_NAMES
    from src.evaluation.metrics import aggregate_seed_results
    model = build_model('resnet18').eval()
    path = tmp_path / 'resnet18_seed42_best.pth'
    torch.save({'model_name': 'resnet18', 'model_kwargs': {'num_classes': 6, 'dropout': 0.2},
                'model_state_dict': model.state_dict(), 'norm_mean': [0.5]*3,
                'norm_std': [0.2]*3, 'class_names': CLASS_NAMES}, path)
    dataset = TensorDataset(torch.randn(6, 3, 32, 32), torch.arange(6))
    dataset.labels = list(range(6))
    loader = DataLoader(dataset, batch_size=6)
    split = _evaluate_split(model, loader, torch.device('cpu'), list(CLASS_NAMES))
    result = {'seed': 42, 'model_name': 'resnet18', 'best_epoch': 1,
              'val_macro_f1_ckpt': 0.1, 'checkpoint_path': str(path),
              'splits': {'test_neu_clean': split}, 'params_m': 11.2,
              'flops_g': 1.8, 'file_size_mb': 44, 'cpu_latency_ms': 10, 'gpu_latency_ms': None}
    history = {key: [0.1, 0.2] for key in ('train_loss', 'val_loss', 'train_acc', 'val_acc', 'val_f1', 'lrs')}
    export_figures(result, history, {'test_neu_clean': loader}, tmp_path)
    pd.DataFrame([{'seed': 42, 'class': name, 'f1': 0} for name in CLASS_NAMES]).to_csv(tmp_path / 'per_class.csv', index=False)
    summary = {'test_neu_clean': aggregate_seed_results([result])}
    write_report(tmp_path, {'epochs': 2, 'seeds': [42], 'development_test': True}, [result], summary)
    document = (tmp_path / 'Bao_cao_ResNet18.html').read_text(encoding='utf-8')
    assert document.count('<h2>') == 6
    assert 'data:image/png;base64,' in document
    assert (tmp_path / 'resnet18_seed42_test_neu_clean_confusion.csv').exists()
    assert np.load(tmp_path / 'resnet18_seed42_embeddings.npz')['embeddings'].shape == (6, 512)


def test_ca_resnet18_forward_gradcam_and_checkpoint(tmp_path):
    model = build_model('ca_resnet18', drop_path_rate=0.15).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits, features = model.forward_with_features(x)
    assert logits.shape == (2, 6)
    assert features.shape == (2, 512)
    assert model.conv_head is model.ca4

    single = torch.randn(1, 3, 64, 64)
    model(single).sum().backward()
    assert model.backbone.conv1.weight.grad is not None
    with GradCAM(model, target_layer=model.conv_head) as cam:
        heat, pred, probs = cam.generate(single)
    assert heat.shape == (64, 64) and np.isfinite(heat).all()
    assert 0 <= pred < 6 and probs.shape == (6,)

    path = tmp_path / 'ca_resnet18_seed42_best.pth'
    torch.save({
        'model_name': 'ca_resnet18',
        'model_kwargs': {'num_classes': 6, 'dropout': 0.2, 'drop_path_rate': 0.15},
        'model_state_dict': model.state_dict(),
        'norm_mean': [0.5] * 3,
        'norm_std': [0.2] * 3,
    }, path)
    reloaded, _ = load_model_from_checkpoint(path)
    with torch.no_grad():
        assert reloaded(x).shape == (2, 6)
