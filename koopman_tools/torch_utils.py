import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

class TimeSeriesNet(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=64, output_dim=1):
        super(TimeSeriesNet, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

def create_torch_dataset(data, eigenvectors, indicators):

    # data shape = (samples, features)
    # eigenvectors shape = (features, modes)
    # indicators shape = (samples)

    n_vectors = eigenvectors.shape[1]
    n_samples = indicators.shape[0]
    eigenfunctions = (data @ eigenvectors).real # shape = (samples, modes)

    X, Y = [], []
    for i in range(n_samples):
        X.append(eigenfunctions[i,:])
        Y.append(indicators[i])

    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)

def create_single_torch_dataset(data, eigenvectors):

    # data shape = (samples, features)
    # eigenvectors shape = (features, modes)

    n_vectors = eigenvectors.shape[1]
    n_samples = data.shape[0]
    eigenfunctions = (data @ eigenvectors).real # shape = (samples, modes)

    X = []
    for i in range(n_samples):
        X.append(eigenfunctions[i,:])

    return torch.tensor(X, dtype=torch.float32)

def visualize_network_graph(model):
    """
    Draws a neural network graph with lines connecting neurons.
    Line darkness represents magnitude of the weight.
    """
    # Extract only Linear layers
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]

    # Get layer sizes
    layer_sizes = []
    for layer in layers:
        layer_sizes.append(layer.in_features)
    layer_sizes.append(layers[-1].out_features)

    # Positions of neurons for visualization
    x_spacing = 3
    positions = []   # e.g., positions[layer][neuron] = (x,y)

    for i, size in enumerate(layer_sizes):
        xs = i * x_spacing
        ys = np.linspace(0, -size+1, size)  # vertical spacing
        layer_positions = [(xs, y) for y in ys]
        positions.append(layer_positions)

    # Plot
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    ax.set_facecolor('white')

    # Draw connections layer by layer
    for li, layer in enumerate(layers):
        W = layer.weight.detach().cpu().numpy()
        max_w = np.abs(W).max() + 1e-8  # to normalize line darkness

        for i, (x1, y1) in enumerate(positions[li]):          # neurons in previous layer
            for j, (x2, y2) in enumerate(positions[li+1]):    # neurons in next layer
                w = W[j, i]   # weight from neuron i → neuron j
                alpha = abs(w) / max_w

                ax.plot([x1, x2], [y1, y2],
                        color='black',
                        alpha=alpha,
                        linewidth=1.5 * alpha + 0.1)

    # Draw neurons
    for layer in positions:
        for (x, y) in layer:
            circle = plt.Circle((x, y), 0.15, color='skyblue', ec='black')
            ax.add_patch(circle)

    # Remove axes
    plt.axis('equal')
    plt.axis('off')
    plt.title("Neural Network Weight Visualization\n(darker = stronger weight)")
    plt.show()

def visualize_weights(model):
    """
    Visualize all Linear layer weights in a PyTorch model.
    Produces one heatmap per layer.
    """
    layer_idx = 0

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            W = module.weight.detach().cpu().numpy()

            plt.figure(figsize=(6, 4))
            plt.imshow(W, aspect='auto')
            plt.colorbar()
            plt.title(f"Layer {layer_idx}: {name} weight matrix\nshape={W.shape}")
            plt.xlabel("Input Neurons")
            plt.ylabel("Output Neurons")
            plt.tight_layout()
            plt.show()

            layer_idx += 1

def visualize_input_importance(model):
    # grab the first Linear layer
    first_layer = None
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            first_layer = m
            break

    W = first_layer.weight.detach().cpu().numpy()   # shape (hidden_dim, input_dim)
    importance = np.sum(np.abs(W), axis=0)          # shape (input_dim,)

    plt.figure(figsize=(8, 4))
    plt.bar(range(len(importance)), importance)
    plt.xlabel("Input Neuron Index")
    plt.ylabel("Importance (|weights| sum)")
    plt.title("Input Feature Importances by First-Layer Weights")
    plt.show()

    return importance
