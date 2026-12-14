"""Train-from-scratch ResNet-18 with the project's feature extraction API."""

import torch
from torch import nn
from torchvision.models import resnet18


class ResNet18Base(nn.Module):
    """Standard 512-D ResNet-18 backbone and dropout classification head."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.2):
        super().__init__()
        self.backbone = resnet18(weights=None, num_classes=num_classes)
        self.dropout = nn.Dropout(dropout)
        self.feature_dim = 512

    @property
    def layer4(self):
        return self.backbone.layer4

    @property
    def conv_head(self):
        # Property avoids registering the same module twice in checkpoints.
        return self.layer4[-1]

    def extract_features(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        return torch.flatten(b.avgpool(x), 1)

    def forward_with_features(self, x):
        features = self.extract_features(x)
        return self.backbone.fc(self.dropout(features)), features

    def forward(self, x):
        return self.forward_with_features(x)[0]
