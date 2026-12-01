import os
import sys
import joblib

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, jsonify, request
import torch
import numpy as np
import pandas as pd

from helpers.model import model
from helpers.attribution import get_ig_attributions

labels = {0: "ckd", 1: "notckd"}

# Load artifacts from ckd/src/model (single source of truth)
model_dir = os.path.join(os.path.dirname(__file__), "..", "ckd", "src", "model")
model_path = os.path.join(model_dir, "trained_model.pt")
scaler_path = os.path.join(model_dir, "scaler.pkl")

# Load Model Weights
model.model.load_state_dict(torch.load(model_path, weights_only=True))
scaler = joblib.load(scaler_path)

# Evaluate Model
model.model.eval()

app = Flask(__name__)


@app.route("/")
def hello():
    return "Hello World!"


@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        data = request.get_json(force=True)

        arr = np.array(data["values"]).reshape(1, -1)
        arr_df = pd.DataFrame(arr, columns=scaler.feature_names_in_)
        feats = scaler.transform(arr_df)

        x = torch.Tensor(feats)
        output = model.model(x).to(torch.float32)

        if len(output.shape) == 1:
            output = output.reshape(1, *output.shape)
        pred = output.argmax(dim=1, keepdim=True)
        probs = output.softmax(dim=1)
        label_idx = pred.item()
        confidence = probs.max().item() * 100
        probs = [f"{(prob * 100):.2f}%" for prob in probs.tolist()[0]]

        attr = get_ig_attributions(
            model,
            feats,
            unscaled_x_np=arr,
            feature_names=scaler.feature_names_in_,
            target_class=label_idx,
            steps=50,
            top_k=12,
        )

        return jsonify(
            {
                "class": label_idx,
                "prediction": labels[label_idx],
                "confidence": f"{confidence}%",
                "probabilities": {"ckd": probs[0], "notckd": probs[1]},
                "top_attributions": attr['top_attributions'],
                "text_prediction": f"Our model inference shows that this patient has a ~{confidence:.2f}% likehood of {labels[label_idx].upper()}. With probability of CKD at {probs[0]}, and probability of NOTCKD at {probs[1]}.",
                "convergence_delta": attr['convergence_delta'],
            }
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)
