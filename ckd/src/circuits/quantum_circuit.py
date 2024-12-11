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
    circuit.rx(parameters[0], 0)
    circuit.crx(parameters[1], 0, 1)
    circuit.cry(parameters[2], 1, 2)
    circuit.cx(0, 1)
    circuit.cx(1, 2)

    return circuit
