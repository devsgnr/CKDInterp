import torch
import torch.nn as nn
from qiskit_machine_learning.connectors import TorchConnector

def Build_Front(n_features=13):
    return nn.Sequential(
        nn.Linear(n_features, 6),
        nn.Sigmoid(),
        nn.Linear(6, 3),
        nn.Sigmoid(),
    )

class HybridQuantumClassifier(nn.Module):
    def __init__(self, qnn, n_features=13):
        super(HybridQuantumClassifier, self).__init__()
        self.front = Build_Front(n_features)
        self.QNN = TorchConnector(qnn)
        self.head = nn.Linear(1, 2)

    def forward(self, x: torch.Tensor):
        return self.head(self.QNN(self.front(x)))
