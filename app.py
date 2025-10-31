import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- PAGE CONFIG ---
st.set_page_config(page_title="Next Word Predictor ", page_icon="🚀", layout="centered")

# --- CUSTOM STYLES ---
st.markdown("""
    <style>
    body {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: #fff;
        font-family: 'Poppins', sans-serif;
    }
    .main-title {
        text-align: center;
        color: #00FFFF;
        font-size: 40px;
        font-weight: 700;
        text-shadow: 0 0 20px #00FFFF;
    }
    .stTextInput > div > div > input {
        background-color: #0A192F;
        color: #00FFFF;
        border: 2px solid #00FFFF;
        border-radius: 10px;
        font-size: 16px;
    }
    .stButton > button {
        background: linear-gradient(45deg, #00FFFF, #007BFF);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6em 1.4em;
        font-size: 16px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton > button:hover {
        transform: scale(1.1);
        box-shadow: 0 0 15px #00FFFF;
    }
    .result {
        text-align: center;
        margin-top: 20px;
        font-size: 25px;
        color: #00FFB3;
        text-shadow: 0 0 10px #00FFB3;
    }
    </style>
""", unsafe_allow_html=True)

# --- TITLE ---
st.markdown("<div class='main-title'>Next Word Predictor — LSTM Edition</div>", unsafe_allow_html=True)

# --- LOAD MODEL & TOKENIZER ---
@st.cache_resource
def load_resources():
    model = load_model("next_word_lstm_215.h5", compile=False)
    with open("tokenizer.pickle", "rb") as handle:
        tokenizer = pickle.load(handle)
    reverse_word_index = {index: word for word, index in tokenizer.word_index.items()}
    return model, tokenizer, reverse_word_index

model, tokenizer, reverse_word_index = load_resources()
max_sequence_len = model.input_shape[1] + 1

# --- PREDICTION FUNCTION ---
def predict_next_word(text):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)[0]
    return reverse_word_index.get(predicted_word_index, "Unknown")

# --- INPUT + PREDICT ---
input_text = st.text_input(" Enter a sequence of words:", "To be or not to be")

if st.button("Predict Next Word"):
    next_word = predict_next_word(input_text)
    st.markdown(f"<div class='result'> Predicted Next Word: <b>{next_word}</b></div>", unsafe_allow_html=True)
