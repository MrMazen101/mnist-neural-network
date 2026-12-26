import numpy as np
import pandas as pd
import streamlit as st

from config import Config
from model import ACTIVATIONS
from predict import load_model, load_samples, predict
from train import run

st.set_page_config(page_title="Digit Recogniser", page_icon="🧠")
st.title("🧠 Digit Recogniser")
st.write("A small neural network that reads handwritten digits.")

recognise, training = st.tabs(["Recognise a digit", "Train your own"])


@st.cache_data
def recognise_samples():
    model, accuracy = load_model()
    images, digits = load_samples()
    return images, digits, predict(model, images), accuracy


with recognise:
    images, digits, chances, accuracy = recognise_samples()
    guesses = chances.argmax(axis=1)
    mistakes = np.flatnonzero(guesses != digits)
    groups = {f"All {len(digits):,} images": np.arange(len(digits)), f"The {len(mistakes)} it gets wrong": mistakes}
    st.caption(f"These images were not used for training. The network reads {accuracy:.1%} of the full test set correctly.")
    group = groups[st.radio("Show", list(groups), horizontal=True)]
    image = group[st.slider("Image", 1, len(group), 1) - 1]

    picture, answer = st.columns([1, 2])
    picture.image(np.kron(255 - images[image], np.ones((8, 8), dtype=np.uint8)), width=224)
    cells = answer.columns(3)
    cells[0].metric("Prediction", int(guesses[image]))
    cells[1].metric("Confidence", f"{chances[image].max():.0%}")
    cells[2].metric("Correct answer", int(digits[image]))
    answer.bar_chart(pd.DataFrame({"Digit": range(10), "Chance": chances[image]}), x="Digit", y="Chance",
                     color="#2563eb", height=210)

with training:
    st.write("Choose the settings, train the network, and watch its accuracy on images it has not seen.")
    defaults = Config()
    left, right = st.columns(2)
    config = Config(
        epochs=left.slider("Epochs", 1, 20, 3),
        batch_size=right.selectbox("Batch size", [16, 32, 64, 128], index=2),
        learning_rate=left.number_input("Learning rate", 0.0001, 0.1, defaults.learning_rate, format="%.4f"),
        activation=right.selectbox("Activation", list(ACTIVATIONS)),
        model_path="models/last_run.pt",  # keep the network used in the first tab
    )

    if st.button("Start training", type="primary"):
        progress = st.progress(0.0, text="Loading data...")
        rows = []

        def show(result):
            rows.append(result)
            progress.progress(
                result["epoch"] / config.epochs,
                text=f"Epoch {result['epoch']} of {config.epochs}: test accuracy {result['test_accuracy']:.2%}",
            )

        _, history = run(config, show)
        st.metric("Final test accuracy", f"{history[-1]['test_accuracy']:.2%}")
        st.line_chart(rows, x="epoch", y="test_accuracy")
        st.dataframe(rows, hide_index=True)
