# MNIST Neural Network

![tests](https://github.com/MrMazen101/mnist-neural-network/actions/workflows/tests.yml/badge.svg)

A small PyTorch network that recognises handwritten digits, with a Streamlit dashboard for trying
different training settings.

**Test accuracy: 96.7%** after 10 epochs, on 10,000 images the network did not train on.

![Test accuracy by epoch](docs/accuracy.png)

Accuracy levels off after about five epochs while the training loss keeps falling, so longer training
with these settings brings little.

## Run it

```bash
pip install -r requirements.txt
python train.py            # train from the command line
streamlit run app.py       # or use the dashboard
```

MNIST downloads automatically on the first run. Options for `train.py`: `--epochs`, `--batch-size`,
`--learning-rate` and `--activation` (`relu`, `tanh` or `sigmoid`).

## Network

784 inputs (28×28 pixels) → 128 hidden units → 10 outputs, trained with Adam and cross-entropy loss.

| File | Purpose |
|---|---|
| `model.py` | The network |
| `dataset.py` | MNIST training and test data |
| `engine.py` | Training loop and accuracy |
| `train.py` | Command line training |
| `app.py` | Dashboard |

## Tests

```bash
pip install pytest
pytest
```

The tests use generated images, so they do not download MNIST.
