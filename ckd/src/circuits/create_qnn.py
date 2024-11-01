from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import ParameterVector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit import QuantumCircuit
import numpy as np
from functools import reduce

# Local Modules
from circuits.quantum_circuit import GHZCircuit


def CreateQNN():
    initial_qc = GHZCircuit(3, [np.pi, np.pi, np.pi])

    def map_data(x):
        coeff = reduce(lambda m, n: m * n, np.pi - x)
        return coeff

    feature_map = ZZFeatureMap(
        3, entanglement="linear", reps=1, insert_barriers=True, data_map_func=map_data
    )
    ansatz = RealAmplitudes(
        3, entanglement="linear", reps=1, initial_state=initial_qc, insert_barriers=True
    )
    observable = SparsePauliOp.from_list([("Y" * initial_qc.num_qubits, 3)])

    qc = QuantumCircuit(3)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)

    QNN = EstimatorQNN(
        circuit=qc,
        observables=observable,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,
    )

    return QNN
