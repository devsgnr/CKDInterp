import torch
import torch.nn as nn
from circuits.quantum_circuit import QuantumLayer


class HybridQuantumClassifier(nn.Module):
    def __init__(self):
        super(HybridQuantumClassifier, self).__init__()
        self.fc1 = nn.Linear(10, 8)
        self.fc2 = nn.Linear(8, 3)
        self.ql = QuantumLayer(method="statevector")

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.ql(x)

        return torch.cat((x, 1 - x), -1)
