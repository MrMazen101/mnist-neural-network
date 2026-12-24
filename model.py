import torch.nn as nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


class NeuralNetwork(nn.Module):
    """A fully connected network with one hidden layer."""

    def __init__(self, hidden_size=128, activation="relu", input_size=28 * 28, num_classes=10):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation '{activation}'. Choose from {sorted(ACTIVATIONS)}.")
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, hidden_size),
            ACTIVATIONS[activation](),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, images):
        return self.layers(images)
