import torch
from torch import nn
from torchvision import models

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

class TwoStreamSHIELD(nn.Module):
    """The paper's network: separate MobileNetV3-Small encoders for face and eyes."""
    def __init__(self, pretrained=True):
        super().__init__()
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.face_features = models.mobilenet_v3_small(weights=w).features
        self.eye_features = models.mobilenet_v3_small(weights=w).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Linear(1152, 512), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(512, 2))

    def forward(self, face, eyes):
        f = self.pool(self.face_features(face)).flatten(1)
        e = self.pool(self.eye_features(eyes)).flatten(1)
        return self.classifier(torch.cat([f, e], 1))
