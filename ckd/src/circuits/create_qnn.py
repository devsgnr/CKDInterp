from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_ibm_runtime import QiskitRuntimeService
from circuits.quantum_circuit import GHZCircuit
import numpy as np
from functools import reduce

"""
# QiskitRuntimeService is a service that allows you to run quantum circuits on IBM Quantum systems
"""
# service = QiskitRuntimeService()

"""
# Backend is the IBM Quantum system that the quantum circuit will run on
"""
# backend = service.backend("ibm_kyiv", instance="ibm-q/open/main")


# CreateQNN function creates a Quantum Neural Network (QNN) using the GHZCircuit
def CreateQNN():
    qc = GHZCircuit()

    def map_data(x):
        coeff = reduce(lambda m, n: m * n, np.pi - x)
        return coeff

    feature_map = ZZFeatureMap(3, entanglement="full", reps=3, data_map_func=map_data)
    ansatz = RealAmplitudes(3, entanglement="full", reps=3)

    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)

    QNN = EstimatorQNN(
        circuit=qc,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,
    )

    return QNN
