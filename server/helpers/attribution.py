import numpy as np
import torch
from captum.attr import IntegratedGradients

# Helper: Attribution with Integrated Gradients (captum)
def get_ig_attributions(model, x_np: np.ndarray, unscaled_x_np: np.ndarray, feature_names, target_class: int, steps=50, top_k=6):
    """
    model: torch model; expects input shape (batch, features) -> raw logits or probs
    x_np: numpy array shape (1, n_features) (after scaler.transform)
    unscaled_x_np: numpy array shape (1, n_features) (not scaled)
    feature_names: list of string feature names (length n_features)
    target_class: integer index of class to attribute to (0-based)
    steps: IG steps
    top_k: how many top features to return
    """
    model.model.eval()  # ensure eval mode
    device = next(model.model.parameters()).device if any(p.requires_grad for p in model.model.parameters()) else torch.device("cpu")
    x = torch.tensor(x_np, dtype=torch.float32, device=device, requires_grad=True)

    # default baseline: zero vector
    baseline_np = np.zeros_like(x_np)
    baseline = torch.tensor(baseline_np, dtype=torch.float32, device=device)

    # forward wrapper: return scalar score for target class (logit or prob)
    def forward_fn(inp):
        out = model.model(inp)  # shape (n, classes) or (n,1,classes)
        if out.dim() == 3:
            out = out.squeeze(1)
        # ensure probabilities: softmax
        probs = torch.softmax(out, dim=1)
        # return the probability scalar for target class
        return probs[:, target_class]

    ig = IntegratedGradients(forward_fn)
    attributions, delta = ig.attribute(inputs=x, baselines=baseline, target=None, return_convergence_delta=True, n_steps=steps)
    # attributions shape (1, n_features)
    at_np = attributions.detach().cpu().numpy()[0]
    # Sign matters: positive means increases probability for target class
    abs_vals = np.abs(at_np)
    total_abs = abs_vals.sum() if abs_vals.sum() != 0 else 1.0
    top_idx = np.argsort(abs_vals)[::-1][:top_k]

    results = []
    for i in top_idx:
        results.append({
            "feature": feature_names[i],
            "value": float(x_np[0, i]),
            "unscaled_value": float(unscaled_x_np[0, i]),
            "attribution": float(at_np[i]),  # signed
            "abs": float(abs_vals[i]),
            "pct_of_total": float(abs_vals[i] / total_abs)
        })
    return {"top_attributions": results, "convergence_delta": delta.detach().cpu().numpy().item()}