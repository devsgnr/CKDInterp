import numpy as np
import qiskit
from qiskit import transpile, assemble


# The GHZQuantumCircuit class is based on the GHZ state
# run the first qubit `qubits[0]` through a Hadamard
# gate and the entangling `qubits[0]` to `qubits[1]` and then
# entangling `qubits[1]` to `qubits[2]`
class GHZQuantumCircuit:
    def __init__(self, backend, shots, n_qubits=3):
        # -- Quantum Circuit Definition
        self._circuit = qiskit.QuantumCircuit(n_qubits, n_qubits)
        qubits = [i for i in range(n_qubits)]

        self.params = [
            qiskit.circuit.Parameter("theta"),
            qiskit.circuit.Parameter("pi"),
            qiskit.circuit.Parameter("zeta"),
        ]

        # -- Greenberger-Horne-Zeilinger (GHZ) State - Entangle 3 Qubits
        self._circuit.h(qubits[0])
        self._circuit.ry(self.params[0], qubits[0])
        self._circuit.cry(self.params[1], qubits[0], qubits[1])
        self._circuit.cry(self.params[2], qubits[1], qubits[2])
        # -- End of Greenberger-Horne-Zeilinger (GHZ) State

        self._circuit.measure_all()
        # -- End of Quantum Circuit Definition --
        self.backend = backend
        self.shots = shots

    def run(self, thetas):
        self._circuit = self._circuit.assign_parameters(self.params)
        transpile_quantum_circuit = transpile(self._circuit, self.backend)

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

        # Broadcast
        broadcast = states * probabilities

        # Get State Expectation
        expectation = np.sum(broadcast)

        print(counts, states * probabilities, probabilities, broadcast)

        return np.array([expectation])
