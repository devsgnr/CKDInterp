import torch
import torch.nn as nn
import torch.optim as optim
from circuits.create_qnn import CreateQNN
from classifiers.hybrid import HybridQuantumClassifier
from custom_bundlers.hybrid_bundler import HybridBundler

labels = {1: "ckd", 0: "notckd"}
batch_size = 8

model = HybridBundler(
    HybridQuantumClassifier(CreateQNN()),
    loss_fn=nn.NLLLoss,
    optim=optim.Adam,
    batch_size=batch_size,
    epochs=10,
    lr=0.01,
    verbose=False,
)

# Load trained model .pt file
model.model.load_state_dict(
    torch.load(
        "/Users/emmanuelwatila/Documents/personal/ckd_project/ckd/src/trained_model.pt",
        weights_only=True,
        map_location="cpu",
    )
)

# Model Evaluation
model.model.eval()


# Create a simplified wrapper for deployment
class CKDPredictor(nn.Module):
    def __init__(self, trained_model):
        super().__init__()
        self.trained_model = trained_model
        self.labels = {1: "ckd", 0: "notckd"}

    def forward(self, x):
        with torch.no_grad():
            logits = self.trained_model(x)
            # Handle 4D output: average across spatial dimensions but keep class dimension
            if len(logits.shape) == 4:
                # Shape is [batch, channels, height, width] where width=2 (classes)
                # Average across height dimension only
                logits = logits.mean(dim=2)  # Average over height (12 -> 1)
                logits = logits.squeeze(1)  # Remove channel dimension [batch, classes]
            probabilities = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probabilities, dim=-1)
            return {
                "logits": logits,
                "probabilities": probabilities,
                "predictions": predictions,
            }

    def predict(self, x):
        """Human-readable prediction"""
        result = self.forward(x)
        pred_idx = result["predictions"][0].item()
        probs = result["probabilities"][0]  # Get probabilities for first batch
        confidence = probs.max().item()
        return {
            "prediction": self.labels[pred_idx],
            "confidence": confidence,
            "probabilities": {
                "notckd": probs[0].item(),  # Class 0
                "ckd": probs[1].item(),  # Class 1
            },
        }


# Create the predictor
predictor = CKDPredictor(model.model)

# Test with example input
example_input = torch.rand(1, 1, 12, 12)

result = predictor.predict(example_input)
print(f"Prediction: {result}")

# Save the complete model (not TorchScript, but compatible with Hugging Face)
torch.save(
    {
        "model_state_dict": model.model.state_dict(),
        "predictor": predictor,
        "labels": labels,
        "input_shape": (1, 1, 12, 12),
    },
    "ckd_model_for_hf.pt",
)

print("Model saved as 'ckd_model_for_hf.pt' - ready for Hugging Face deployment")
