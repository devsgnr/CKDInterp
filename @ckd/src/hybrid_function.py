import torch
import torch.nn as nn
from torch.autograd import Function
import numpy as np
from quatum_circuit import GHZQuantumCircuit


class HybridFunction(Function):
    @staticmethod
    def forward(ctx, input, quantum_circuit, shift):
        ctx.shift = shift
        ctx.quantum_circuit = quantum_circuit

        expectation_pi = quantum_circuit.run(input[0].tolist())
        expectation_theta = quantum_circuit.run(input[1].tolist())
        expectation_zeta = quantum_circuit.run(input[2].tolist())

        result = torch.tensor([expectation_pi, expectation_theta, expectation_zeta])
        return result

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors
        input_list = np.array(input.tolist())

        shift_right = input_list + np.ones(input_list.shape) * ctx.shift
        shift_left = input_list - np.ones(input_list.shape) * ctx.shift

        gradients = []
        for i in range(len(input_list)):
            expectation_right = ctx.quantum_circuit.run(shift_right[i])[0]
            expectation_left = ctx.quantum_circuit.run(shift_left[i])[0]

            gradient = torch.tensor([expectation_right]) - torch.tensor(
                [expectation_left]
            )
            gradients.append(gradient)
        gradients = np.array([gradients]).T
        return torch.tensor([gradients]).float() * grad_output.float(), None, None


class Hybrid(nn.Module):
    def __init__(self, backend, shots, shift):
        super(Hybrid, self).__init__()
        self.quantum_circuit = GHZQuantumCircuit(backend, shots, 3)
        self.shift = shift

    def forward(self, input):
        return HybridFunction.apply(input, self.quantum_circuit, self.shift)
