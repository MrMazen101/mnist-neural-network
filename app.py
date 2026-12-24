import streamlit as st

from config import Config
from model import ACTIVATIONS
from train import run

st.set_page_config(page_title="MNIST Training Dashboard", page_icon="🧠")
st.title("🧠 Neural Network Training Dashboard")
st.write("Choose the settings, train the network, and watch its accuracy on images it has not seen.")

defaults = Config()
st.sidebar.header("Hyperparameters")
config = Config(
    epochs=st.sidebar.slider("Epochs", 1, 20, 3),
    batch_size=st.sidebar.selectbox("Batch size", [16, 32, 64, 128], index=2),
    learning_rate=st.sidebar.number_input("Learning rate", 0.0001, 0.1, defaults.learning_rate, format="%.4f"),
    activation=st.sidebar.selectbox("Activation", list(ACTIVATIONS)),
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
