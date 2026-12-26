# MNIST Neural Network

![tests](https://github.com/MrMazen101/mnist-neural-network/actions/workflows/tests.yml/badge.svg)

A small PyTorch network that recognises handwritten digits, with a Streamlit app that shows its answers, its
mistakes and the effect of different training settings.

**Test accuracy: 96.7%** after 10 epochs, on 10,000 images the network did not train on.

![Reading digits, looking at mistakes and training a new network](docs/demo.gif)

![Test accuracy by epoch](docs/accuracy.png)

Accuracy levels off after about five epochs while the training loss keeps falling, so longer training
with these settings brings little.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py       # the app, with a trained network included
python train.py            # train it again
```

MNIST (10 MB) downloads automatically the first time you train. Options for `train.py`: `--epochs`, `--batch-size`,
`--learning-rate` and `--activation` (`relu`, `tanh` or `sigmoid`).

## Network

784 inputs (28×28 pixels) → 128 hidden units → 10 outputs, trained with Adam and cross-entropy loss.

| File | Purpose |
|---|---|
| `model.py` | The network |
| `dataset.py` | MNIST training and test data |
| `engine.py` | Training loop and accuracy |
| `train.py` | Command line training |
| `predict.py` | Reads digits with the trained network |
| `app.py` | The app |

## Tests

```bash
pip install pytest
pytest
```

The tests use generated images, and the samples in this repository, so they do not download MNIST.

## Data

[MNIST](https://keras.io/api/datasets/mnist/) by Yann LeCun and Corinna Cortes, shared under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). `samples/digits.npz` holds the first 1,000 test images.
