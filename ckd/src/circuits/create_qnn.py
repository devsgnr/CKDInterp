from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer.noise import NoiseModel
from qiskit.compiler import transpile
from qiskit import QuantumCircuit

from .quantum_circuit import GHZCircuit

import numpy as np
from functools import reduce

def BuildCircuit():
    ghz_base = GHZCircuit()
    
    def map_data(x):
        coeff = reduce(lambda m, n: m * n, np.pi - x)
        return coeff
    
    feature_map = ZZFeatureMap(3, entanglement="linear", reps=1, data_map_func=map_data)
    ansatz = RealAmplitudes(3, entanglement="linear", reps=1)

    def draw():
        feature_map.decompose().draw(output="latex", style="bw", filename="../../../images/zz_feature_map.pdf")
        ansatz.decompose().draw(output="latex", style="bw", filename="../../../images/real_amplitudes.pdf")
        ghz_base.draw(output="latex", style="bw", filename="../../../images/ghz_circuit.pdf")
    
    qc = QuantumCircuit(3)
    qc.compose(ghz_base, inplace=True)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)
    
    weights = list(ansatz.parameters) + list(ghz_base.parameters)

    return qc, feature_map.parameters, weights, draw

# CreateQNN function creates a Quantum Neural Network (QNN) using the GHZCircuit
def CreateQNN():
    """
    # Backend is the IBM Quantum system the quantum circuit will run on for now FakeManilaV2
    @ FakeManilaV2 contain real noisy calibration from a 5-qubit quantum computer
    """
    backend = FakeManilaV2()

    qc, input_params, weights, _ = BuildCircuit()

    estimator = AerEstimator.from_backend(backend=backend)
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)

    estimator = AerEstimator(options={"backend_options": {
        "method": "density_matrix",
        "noise_model": NoiseModel.from_backend(backend),
    }})

    gradient = ParamShiftEstimatorGradient(estimator=estimator, pass_manager=pm)

    QNN = EstimatorQNN(
        circuit=qc,
        estimator=estimator,
        pass_manager=pm,
        input_params=input_params,
        weight_params=weights,
        gradient=gradient,
        input_gradients=True,
    )

    return QNN
