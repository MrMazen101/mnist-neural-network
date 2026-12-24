from dataclasses import dataclass


@dataclass
class Config:
    epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 0.001
    hidden_size: int = 128
    activation: str = "relu"  # relu, tanh or sigmoid
    seed: int = 42
    data_dir: str = "data"
    model_path: str = "models/mnist_mlp.pt"
