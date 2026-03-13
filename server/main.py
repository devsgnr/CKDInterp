from flask import Flask, jsonify, request
import torch
import torch.nn as nn
import torch.optim as optim

from custom_bundlers.hybrid_bundler import HybridBundler
from classifiers.hybrid import HybridQuantumClassifier
from circuits.create_qnn import CreateQNN

labels = {1: "ckd", 0: "notckd"}

model = HybridBundler(
    model=HybridQuantumClassifier(CreateQNN()),
    loss_fn=nn.NLLLoss,
    optim=optim.Adam,
    batch_size=1,
    epochs=10,
    lr=0.001,
    verbose=False,
)

model.model.load_state_dict(
    torch.load(
        "server/model/trained_model.pt",
        weights_only=True,
    )
)
model.model.eval()

app = Flask(__name__)


@app.route("/")
def hello():
    return "Hello World!"


@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        data = request.get_json(force=True)
        x = torch.Tensor(data["values"])
        output = model.model(x).to(torch.float32)

        if len(output.shape) == 1:
            output = output.reshape(1, *output.shape)
        pred = output.argmax(dim=1, keepdim=True)
        probs = output.softmax(dim=1)
        label_idx = pred.item()
        confidence = probs.max().item() * 100
        probs = [f"{prob * 100}%" for prob in probs.tolist()[0]]

        return jsonify(
            {
                "class": label_idx,
                "prediction": labels[label_idx],
                "confidence": f"{confidence}%",
                "probabilities": {"notckd": probs[0], "ckd": probs[1]},
            }
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)
