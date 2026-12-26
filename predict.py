"""Recognise digits with the trained network."""
from pathlib import Path

import numpy as np
import torch

from config import Config
from model import NeuralNetwork

ROOT = Path(__file__).resolve().parent
SAMPLES_PATH = ROOT / "samples" / "digits.npz"


def load_model(path=ROOT / Config().model_path):
    """Return the trained network and its accuracy on the 10,000 test images."""
    saved = torch.load(path, weights_only=True)
    model = NeuralNetwork(saved["hidden_size"], saved["activation"])
    model.load_state_dict(saved["weights"])
    return model.eval(), saved["test_accuracy"]


def load_samples():
    """Return the first 1,000 MNIST test images, with pixels from 0 to 255, and their digits."""
    with np.load(SAMPLES_PATH) as data:
        return data["images"], data["labels"]


@torch.no_grad()
def predict(model, images):
    """Return the chance of each digit, one row per 28x28 image."""
    pixels = torch.as_tensor(images, dtype=torch.float32).view(-1, 1, 28, 28) / 255
    return torch.softmax(model((pixels - 0.5) / 0.5), dim=1).numpy()
