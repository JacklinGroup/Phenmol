import torch
import torch.nn as nn

class DownstreamPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, task_type='classification', num_classes=2):
        super().__init__()
        self.task_type = task_type

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim // 2, num_classes) # Always linear output for logits
        )

    def forward(self, x):
        return self.head(x)
