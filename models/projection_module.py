import torch
import torch.nn as nn
import torch.nn.functional as F

class ModalityProjection(nn.Module):
    """Project input features into a shared embedding dimension."""
    def __init__(self, input_dim, output_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim * 2),
            nn.LayerNorm(output_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim)
        )
    def forward(self, x):
        if x.dim() > 2:
            x = x.mean(dim=1)
        return self.mlp(x)
