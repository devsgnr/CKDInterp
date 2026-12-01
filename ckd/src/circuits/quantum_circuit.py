import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import HGate, RXGate, CRYGate

"""
# The GHZQuantumCircuit class is based on the GHZ state
# run the first qubit `qubits[0]` through a Hadamard
# gate and the entangling `qubits[0]` to `qubits[1]` and then
# entangling `qubits[1]` to `qubits[2]`
"""


def GHZCircuit():
    circuit = QuantumCircuit(3, name="ParametricGHZCircuit")

    theta_rx = Parameter("θ_rx")
    theta_cry1 = Parameter("θ_cry1")
    theta_cry2 = Parameter("θ_cry2")

    circuit.append(HGate(), [0])
    circuit.append(RXGate(theta_rx), [0])
    circuit.append(CRYGate(theta_cry1), [0, 1])
    circuit.append(CRYGate(theta_cry2), [1, 2])

    return circuit
