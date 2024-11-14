import torch
import torch.nn as nn
from qiskit_machine_learning.connectors import TorchConnector


class HybridQuantumClassifier(nn.Module):
    def __init__(self, qnn):
        super(HybridQuantumClassifier, self).__init__()
        self.fc1 = nn.Linear(10, 5, dtype=torch.float32)
        self.fc2 = nn.Linear(5, 3, dtype=torch.float32)
        self.fc3 = nn.Linear(3, 3, dtype=torch.float32)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.qnn = TorchConnector(qnn)
        self.output = nn.Linear(1, 1, dtype=torch.float32)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.qnn(x)
        x = self.output(x)
        return torch.cat((x, 1 - x), -1)
