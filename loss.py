import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter


def compute_class_weights(dataset, smoothing=1.0):
    """
    Computes class weights inversely proportional to class frequencies.
    
    Formula: weight_c = (N / (K * count_c)) ** smoothing
    where:
      N = total samples
      K = number of classes
      count_c = samples in class c
      smoothing = 1.0 (full inverse frequency), 0.5 (square-root smoothing to soften extremes)
    """
    targets = [s[1] for s in dataset.samples]
    counts = Counter(targets)
    num_classes = len(counts)
    total_samples = len(targets)

    weights = []
    for cls_idx in range(num_classes):
        count = counts[cls_idx]
        w = (total_samples / (num_classes * count)) ** smoothing
        weights.append(w)

    weights = torch.tensor(weights, dtype=torch.float32)
    # Normalize weights so mean is 1.0
    weights = weights / weights.mean()
    return weights


class FocalLoss(nn.Module):
    """
    Focal Loss with class weighting to handle heavy class imbalance and hard examples.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # torch.Tensor of shape (num_classes,) or None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)  # probability of true class
        focal_loss = ((1.0 - p_t) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
