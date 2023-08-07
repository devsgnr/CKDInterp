import numpy as np
import qiskit
from qiskit import transpile, assemble


class QuantumCircuit:
    def __init__(self, n_qubits, backend, shots):
        # -- Quantum Circuit Definition
        self._circuit = qiskit.QuantumCircuit(n_qubits)
        all_qubits = [i for i in range(n_qubits)]
        self.theta = qiskit.circuit.Parameter("theta")

        self._circuit.h(all_qubits)
        self._circuit.barrier()
        self._circuit.ry(self.theta, all_qubits)

        self._circuit.measure_all()
        # -- End of Quantum Circuit Definition --
        self.backend = backend
        self.shots = shots

    def run(self, thetas):
        transpile_quantum_circuit = transpile(self._circuit, self.backend)
        quantum_obj = assemble(
            transpile_quantum_circuit,
            shots=self.shots,
            parameter_binds=[{self.theta: theta} for theta in thetas],
        )
        job = self.backend.run(quantum_obj)
        results = job.result().get_counts()

        counts = np.array(list(results.values()))
        states = np.array(list(results.keys())).astype(float)

        # Compute Probabilities For Each State
        probabilities = counts / self.shots
        # Get State Expectation
        expectation = np.sum(states * probabilities)

        return np.array([expectation])
