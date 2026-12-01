import torch.nn as nn
import torch.optim as optim

from ckd.src.custom_bundlers.hybrid_bundler import HybridBundler
from ckd.src.classifiers.hybrid import HybridQuantumClassifier
from ckd.src.circuits.create_qnn import CreateQNN

model = HybridBundler(
    model=HybridQuantumClassifier(CreateQNN()),
    loss_fn=nn.NLLLoss,
    optim=optim.Adam,
    batch_size=1,
    epochs=10,
    lr=0.001,
    verbose=False,
)