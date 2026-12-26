"""Train the digit classifier: python train.py --epochs 10 --activation relu"""
import argparse
from pathlib import Path

import torch
from torch import nn, optim

from config import Config
from dataset import load_mnist
from engine import accuracy, train_one_epoch
from model import ACTIVATIONS, NeuralNetwork


def run(config, on_epoch=None):
    """Train a model, save it, and return it with the results of each epoch."""
    torch.manual_seed(config.seed)
    train_loader, test_loader = load_mnist(config.data_dir, config.batch_size)
    model = NeuralNetwork(config.hidden_size, config.activation)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, config.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion)
        result = {"epoch": epoch, "loss": loss, "test_accuracy": accuracy(model, test_loader)}
        history.append(result)
        if on_epoch:
            on_epoch(result)

    path = Path(config.model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "weights": model.state_dict(),
        "hidden_size": config.hidden_size,
        "activation": config.activation,
        "test_accuracy": history[-1]["test_accuracy"],
    }, path)
    return model, history


if __name__ == "__main__":
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--activation", choices=sorted(ACTIVATIONS), default=defaults.activation)
    args = parser.parse_args()

    settings = Config(**vars(args))
    run(settings, lambda r: print(
        f"Epoch {r['epoch']}/{settings.epochs}  loss {r['loss']:.4f}  test accuracy {r['test_accuracy']:.2%}"))
    print(f"Saved the model to {settings.model_path}")
