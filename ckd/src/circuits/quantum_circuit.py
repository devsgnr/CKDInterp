import numpy as np
import torch
import torch.nn as nn
from qiskit import Aer, transpile, assemble
from qiskit_aer import AerSimulator
from qiskit import QuantumCircuit

"""
# The GHZQuantumCircuit class is based on the GHZ state
# run the first qubit `qubits[0]` through a Hadamard
# gate and the entangling `qubits[0]` to `qubits[1]` and then
# entangling `qubits[1]` to `qubits[2]`
"""


def GHZCircuit(num_qubit, parameters):
    circuit = QuantumCircuit(num_qubit)
    circuit.h(0)
    circuit.ry(parameters[0], 0)
    circuit.cry(parameters[1], 0, 1)
    circuit.cry(parameters[2], 1, 2)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.save_statevector()

    return circuit


class QuantumLayer(nn.Module):
    def __init__(self, num_qubits=3, method="statevetor"):
        super(QuantumLayer, self).__init__()
        self.num_qubits = num_qubits
        self.method = method

    def run(self):
        simulator = AerSimulator(method=self.method)
        initial_qc = GHZCircuit(self.num_qubits, [np.pi, np.pi, np.pi])

        compiled_circuit = transpile(initial_qc, simulator)
        result = simulator.run(compiled_circuit).result()
        statevector = result.get_statevector(compiled_circuit)

        return np.real(statevector)

    def forward(self, x):
        statevector = self.run()
        return torch.tensor(statevector, dtype=torch.float32)
