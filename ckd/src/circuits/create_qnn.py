from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN
from circuits.quantum_circuit import GHZCircuit
import numpy as np
from functools import reduce


def CreateQNN():
    qc = GHZCircuit(3, [np.pi, np.pi / 2, np.pi / 4])

    def map_data(x):
        coeff = reduce(lambda m, n: m * n, np.pi - x)
        return coeff

    feature_map = ZZFeatureMap(3, entanglement="full", reps=2, data_map_func=map_data)
    ansatz = RealAmplitudes(
        3,
        entanglement="full",
        reps=2,
    )

    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)

    QNN = EstimatorQNN(
        circuit=qc,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,
    )

    return QNN
