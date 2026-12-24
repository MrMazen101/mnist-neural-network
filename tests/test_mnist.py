import sys
from pathlib import Path

import pytest
import torch
from torch import nn, optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import accuracy, train_one_epoch  # noqa: E402
from model import ACTIVATIONS, NeuralNetwork  # noqa: E402


@pytest.fixture
def loader():
    """Images whose brightest row is the label, so the task is easy to learn."""
    torch.manual_seed(0)
    labels = torch.randint(0, 10, (400,))
    images = torch.rand(400, 1, 28, 28) * 0.2
    images[torch.arange(400), 0, labels * 2] = 1.0
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images, labels), batch_size=50)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_output_shape(activation):
    assert NeuralNetwork(activation=activation)(torch.rand(4, 1, 28, 28)).shape == (4, 10)


def test_activation_changes_the_output():
    images = torch.rand(2, 1, 28, 28)
    relu, tanh = NeuralNetwork(activation="relu"), NeuralNetwork(activation="tanh")
    tanh.load_state_dict(relu.state_dict())
    assert not torch.allclose(relu(images), tanh(images))


def test_unknown_activation_is_rejected():
    with pytest.raises(ValueError):
        NeuralNetwork(activation="swish")


def test_training_improves_accuracy(loader):
    torch.manual_seed(0)
    model = NeuralNetwork()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    before = accuracy(model, loader)
    losses = [train_one_epoch(model, loader, optimizer, nn.CrossEntropyLoss()) for _ in range(8)]
    assert losses[-1] < losses[0]
    assert accuracy(model, loader) > max(before, 0.9)
