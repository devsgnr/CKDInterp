import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, RXGate, CRYGate

"""
# The GHZQuantumCircuit class is based on the GHZ state
# run the first qubit `qubits[0]` through a Hadamard
# gate and the entangling `qubits[0]` to `qubits[1]` and then
# entangling `qubits[1]` to `qubits[2]`
"""


def GHZCircuit():
    circuit = QuantumCircuit(3)

    hadamard_gate = HGate()
    ry_gate = RXGate(np.pi)
    cry_gate_2 = CRYGate(np.pi / 2, "π/2")
    cry_gate_3 = CRYGate(np.pi / 4, "π/4")

    circuit.append(hadamard_gate, [0])
    circuit.append(ry_gate, [0])
    circuit.append(cry_gate_2, [0, 1])
    circuit.append(cry_gate_3, [1, 2])

    return circuit
