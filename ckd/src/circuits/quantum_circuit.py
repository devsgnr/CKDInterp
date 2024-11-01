import numpy as np
import qiskit
from qiskit import transpile, assemble
from qiskit import QuantumCircuit

"""
# The GHZQuantumCircuit class is based on the GHZ state
# run the first qubit `qubits[0]` through a Hadamard
# gate and the entangling `qubits[0]` to `qubits[1]` and then
# entangling `qubits[1]` to `qubits[2]`
"""


class GHZQuantumCircuit:
    def __init__(self, backend, shots, num_qubits=3):
        # -- Quantum Circuit Definition
        self.circuit = qiskit.QuantumCircuit(num_qubits)
        qubits = [i for i in range(num_qubits)]

        self.params = [
            qiskit.circuit.Parameter("theta"),
            qiskit.circuit.Parameter("pi"),
            qiskit.circuit.Parameter("zeta"),
        ]

        # -- Greenberger-Horne-Zeilinger (GHZ) State - Entangle 3 Qubits
        self.circuit.h(qubits[0])
        self.circuit.ry(self.params[0], qubits[0])
        self.circuit.cry(self.params[1], qubits[0], qubits[1])
        self.circuit.cry(self.params[2], qubits[1], qubits[2])
        # -- End of Greenberger-Horne-Zeilinger (GHZ) State

        self.circuit.measure_all()
        # -- End of Quantum Circuit Definition --
        self.backend = backend
        self.shots = shots

    def run(self, thetas):
        self.circuit = self.circuit.assign_parameters(self.params)
        transpile_quantum_circuit = transpile(self.circuit, self.backend)

        quantum_obj = assemble(
            transpile_quantum_circuit,
            shots=self.shots,
            parameter_binds=[
                {
                    self.params[0]: thetas[0],
                    self.params[1]: thetas[1],
                    self.params[2]: thetas[2],
                }
            ],
        )

        job = self.backend.run(quantum_obj)
        results = job.result().get_counts()

        counts = np.array(list(results.values()))
        states = np.array(list(results.keys())[0].split(" ")).astype(float)

        # Compute Probabilities For Each State
        probabilities = counts / self.shots

        # Get State Expectation
        expectation = np.sum(states * probabilities)

        return np.array([expectation])


def GHZCircuit(num_qubit, parameters):
    circuit = QuantumCircuit(num_qubit)
    circuit.h(0)
    circuit.ry(parameters[0], 0)
    circuit.cry(parameters[1], 0, 1)
    circuit.cry(parameters[2], 1, 2)

    return circuit
