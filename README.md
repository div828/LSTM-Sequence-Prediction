
# LSTM-Based Sequence Prediction System

## Objective
To build an LSTM-based AI system for next word prediction and deploy it using FastAPI.

---

## Dataset
- Name: Tiny Shakespeare Dataset  
- Source: https://github.com/karpathy/char-rnn  
- Description: A text dataset used for sequence prediction tasks.

---

## Methodology

### 1. Data Preprocessing
- Converted text to lowercase  
- Tokenization using Keras Tokenizer  
- Generated input sequences  
- Applied padding to ensure equal length  

### 2. Model Development
- Built LSTM model using TensorFlow/Keras  
- Architecture:
  - Embedding Layer  
  - LSTM Layer  
  - Dense Layer with softmax activation  
- Loss Function: Categorical Crossentropy  
- Optimizer: Adam  

### 3. Prediction
- Model predicts next word based on input sequence  
- Implemented sequence generation for multiple words  

### 4. Deployment
- Used FastAPI for API deployment  
- Endpoint: `/predict`  
- Returns generated text output  

---

## How to Run

Install dependencies:

```bash
pip install fastapi uvicorn tensorflow numpy
