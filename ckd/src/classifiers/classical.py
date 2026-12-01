import torch
import torch.nn as nn

# Create Classical classifier - called CKDClassifier
class CKDClassifier(nn.Module):
    def __init__(self):
        super(CKDClassifier, self).__init__()
        self.Linear1 = nn.Linear(13, 6, dtype=torch.float32)
        self.Linear2 = nn.Linear(6, 3, dtype=torch.float32)
        self.Head = nn.Linear(3, 2, dtype=torch.float32)
        self.Sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        x = self.Sigmoid(self.Linear1(x))
        x = self.Sigmoid(self.Linear2(x))
        return self.Head(x)
