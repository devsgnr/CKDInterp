import torch
import torch.nn as nn


class BypassClassifier(nn.Module):
    def __init__(self):
        super(BypassClassifier, self).__init__()
        self.Linear1 = nn.Linear(13, 6, dtype=torch.float32)
        self.Linear2 = nn.Linear(6, 3, dtype=torch.float32)
        self.Head = nn.Linear(3, 2, dtype=torch.float32)
        self.Sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        x = self.Linear1(x)
        x = self.Sigmoid(x)
        x = self.Linear2(x)
        x = self.Sigmoid(x)
        return self.Head(x)
