import streamlit as st
import numpy as np
import pickle
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load files
model = load_model("next_word_model.keras")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("config.json") as f:
    config = json.load(f)

max_lenght = config["max_lenght"]

# Prediction function
def predict_next_word(seed_text):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    token_list = pad_sequences([token_list], maxlen=max_lenght-1, padding='pre')
    
    predicted_probs = model.predict(token_list, verbose=0)[0]
    predicted_index = np.argmax(predicted_probs)

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

# UI
st.title("Next Word Prediction App")

text = st.text_input("Enter a sentence")

if st.button("Predict"):
    result = predict_next_word(text)
    st.write("Next word:", result)