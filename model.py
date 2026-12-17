import random
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import (
    mobilenet_v3_large, MobileNet_V3_Large_Weights,
    mobilenet_v3_small, MobileNet_V3_Small_Weights,
    mobilenet_v2, MobileNet_V2_Weights
)


def set_seed(seed: int = 42):
    """Sets random seeds across Python, NumPy, and PyTorch for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_mobilenet(
    model_name: str = "mobilenet_v3_large",
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.2
) -> nn.Module:
    """
    Builds a MobileNet model optimized for Raspberry Pi edge deployment.
    
    Args:
        model_name: 'mobilenet_v3_large' (recommended), 'mobilenet_v3_small', or 'mobilenet_v2'
        num_classes: Number of target categories (3: hazardous, organic, recyclable)
        pretrained: Load ImageNet pretrained backbone
        dropout: Classifier dropout probability
    """
    model_name = model_name.lower()

    if model_name == "mobilenet_v3_large":
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif model_name == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif model_name == "mobilenet_v2":
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[0] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"Unsupported model architecture: {model_name}. Choose from mobilenet_v3_large, mobilenet_v3_small, mobilenet_v2")

    return model
