import torch
import torch.nn as nn


# Create our custom classifier - called CKDClassifier
class CKDClassifier(nn.Module):
    def __init__(self):
        super(CKDClassifier, self).__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 3)
        self.fc3 = nn.Linear(3, 3)
        self.fc4 = nn.Linear(6, 3)
        self.fc5 = nn.Linear(3, 1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()
        self.output = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x = self.sigmoid(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        x = self.fc5(x)
        return x
