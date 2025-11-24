import torch
import torch.nn as nn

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
