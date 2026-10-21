import torch
import torch.nn as nn
import torch.nn.functional as F

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

def grl_hook(x, alpha=1.0):
    return GradientReversalLayer.apply(x, alpha)

class BatchDiscriminator(nn.Module):
    def __init__(self, input_dim, num_batches, use_grl=False):
        super().__init__()
        self.use_grl = use_grl
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_batches)
        )

    def forward(self, x, alpha=1.0):
        if self.use_grl:
            x = grl_hook(x, alpha)
        return self.classifier(x)

class DisentangleModule(nn.Module):
    """Separate an input representation into shared and private spaces."""
    def __init__(self, input_dim=512, hidden_dim=512):
        super().__init__()
        self.shared_proj = nn.Linear(input_dim, hidden_dim)
        self.private_proj = nn.Linear(input_dim, hidden_dim)

    def forward(self, x):
        shared = self.shared_proj(x)
        private = self.private_proj(x)
        return shared, private

class SimplePredictor(nn.Module):
    """Simple MLP prediction head."""
    def __init__(self, input_dim=1024, num_experts=4, output_dim=1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        return self.classifier(x)
