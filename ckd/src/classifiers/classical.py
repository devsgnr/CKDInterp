import torch
import torch.nn as nn

# Create Classical classifier - called CKDClassifier
# Matched counterpart of the hybrid: the quantum layer (3 -> 1, bounded [-1, 1]) is replaced by a small tanh network
class CKDClassifier(nn.Module):
    def __init__(self):
        super(CKDClassifier, self).__init__()
        self.Linear1 = nn.Linear(13, 6, dtype=torch.float32)
        self.Linear2 = nn.Linear(6, 3, dtype=torch.float32)
        self.Linear3 = nn.Linear(3, 2, dtype=torch.float32)
        self.Linear4 = nn.Linear(2, 1, dtype=torch.float32)
        self.Head = nn.Linear(1, 2, dtype=torch.float32)
        self.Sigmoid = nn.Sigmoid()
        self.Tanh = nn.Tanh()

    def forward(self, x: torch.Tensor):
        x = self.Sigmoid(self.Linear1(x))
        x = self.Sigmoid(self.Linear2(x))
        x = self.Tanh(self.Linear3(x))
        x = self.Tanh(self.Linear4(x))
        return self.Head(x)