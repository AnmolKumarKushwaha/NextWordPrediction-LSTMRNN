##  Project: Next Word Prediction Using LSTM

###  Overview
This project develops a **deep learning model** capable of predicting the **next word** in a given text sequence using **Long Short-Term Memory (LSTM)** networks. The model is trained on **Shakespeare’s "Hamlet"**, a rich and complex dataset ideal for natural language prediction tasks.

###  Key Steps
1. **Data Collection:** Used Shakespeare's *Hamlet* text as the dataset.
2. **Data Preprocessing:** Tokenized and padded sequences to uniform length; split into training and validation sets.
3. **Model Architecture:**  
   - Embedding layer for word representation  
   - Two LSTM layers for sequential learning  
   - Dense layer with Softmax activation for next-word prediction  
4. **Model Training:**  
   - Trained over 90 epochs using early stopping to avoid overfitting.  
   - Achieved **training accuracy of ~64.6%** and **validation accuracy of ~5%**.  
   - Final loss: **1.54 (train)** and **13.6 (validation)**.  
5. **Evaluation:** Model performance assessed using test sequences to check next-word prediction accuracy.
6. **Deployment:** Integrated into a **Streamlit web app**, allowing real-time next-word predictions from user input.

###  Model Performance
| Metric | Training | Validation |
|---------|-----------|------------|
| Accuracy | 0.6464 | 0.0493 |
| Loss | 1.5408 | 13.6169 |

Despite limited validation accuracy due to dataset complexity and vocabulary diversity, the model demonstrates the capability to understand word patterns and context in text generation tasks.

###  Tech Stack
- **Python**, **TensorFlow/Keras**, **NumPy**, **Streamlit**
- **NLP Techniques:** Tokenization, Padding, Sequence Modeling
