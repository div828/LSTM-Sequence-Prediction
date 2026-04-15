from fastapi import FastAPI
import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Initialize app
app = FastAPI()

# Load model and tokenizer
model = tf.keras.models.load_model("lstm_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

# Sequence length (same as training)
max_seq_len = 20


# 🔥 UPDATED GENERATE FUNCTION (WITH RANDOM SAMPLING)
def generate_text(seed_text, next_words=5):
    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences(
            [token_list],
            maxlen=max_seq_len - 1,
            padding='pre'
        )

        predicted_probs = model.predict(token_list, verbose=0)[0]

        # 🔥 RANDOM SAMPLING (FIXED)
        predicted = np.random.choice(len(predicted_probs), p=predicted_probs)

        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break

        seed_text += " " + output_word

    return seed_text


# Home route
@app.get("/")
def home():
    return {"message": "LSTM API Running 🚀"}


# Prediction route
@app.get("/predict")
def predict(text: str):
    result = generate_text(text, 5)
    return {
        "input": text,
        "generated_text": result
    }