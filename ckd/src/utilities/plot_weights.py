import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_layer_weights(weights_dict, feature_names=None, layer_name="Layer"):
    """
    Plots a heatmap for any layer's weights (Linear, QNN, etc.).
    Handles 1D arrays (QNN parameters) and 2D arrays (Linear weight matrices).
    """
    # 1. Convert dictionary values to a clean NumPy array
    tensors = [v.detach().cpu() for v in weights_dict.values()]
    matrix = torch.stack(tensors, dim=0).squeeze().numpy()
    
    # 2. Handle 1D Weight Vectors (like QNN weights or 1D biases)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)  # Reshape to (1, N) for 2D plotting
        row_labels = [layer_name]
        col_labels = [f"Prm{i}" for i in range(matrix.shape[1])]
        figsize = (max(6, matrix.shape[1] * 0.7), min(3.5, matrix.shape[0] * 0.65))

    # 3. Handle 2D Weight Matrices (like Linear layers: Out_Features x In_Features)
    else:
        row_labels = [f"n{i}" for i in range(matrix.shape[0])]
        # Use input feature names if provided and matching; otherwise use index labels
        if feature_names is not None and len(feature_names) == matrix.shape[1]:
            col_labels = feature_names
        else:
            col_labels = [f"x({j})" for j in range(matrix.shape[1])]
        figsize = (max(7, matrix.shape[1] * 0.6), max(3, matrix.shape[0] * 0.6))

    # 4. Build DataFrame
    weight_df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)

    # 5. Render Heatmap
    plt.figure(figsize=figsize)
    sns.heatmap(
        weight_df,
        annot=True,
        fmt=".3f",
        cbar=False,
        cmap="coolwarm",
        square=False,
        center=0,
        annot_kws={"size": 8.5}
    )
    plt.xticks(fontsize=8, rotation=0)
    plt.yticks(fontsize=8, rotation=0)
    plt.title(f"Weights Breakdown: {layer_name}", fontsize=8, pad=10)
  
    plt.savefig(f"../../../images/{layer_name}_weights.svg", format="svg", bbox_inches="tight")
    plt.show()
   