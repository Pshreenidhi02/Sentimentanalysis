#  Sentiment Analysis on Twitter 

##  Overview
This project performs **binary sentiment analysis** on tweets.
It classifies tweets as **positive** or **negative** using **TF-IDF vectorization** and a **deep neural network (DNN)** built with **Keras/TensorFlow**.  

The project focuses on enhancing model accuracy, stability, and interpretability through improved preprocessing, vectorization, and training strategies.

---

##  Key Features
- Clean and preprocess raw tweet text.  
- Transform text into TF-IDF features (up to trigrams).  
- Build a deep fully-connected neural network for classification.  
- Apply class balancing, early stopping, and learning-rate tuning.  
- Visualize model performance (accuracy/loss curves and word clouds).  
- Save the trained model for reuse.  

---

## Dataset
- **Source:** [Sentiment140 Dataset](https://www.kaggle.com/datasets/kazanova/sentiment140)  
- **Size:** 1.6 million tweets  
- **Columns Used:**  
  - `text` → raw tweet content  
  - `target` → sentiment label (0 = negative, 4 = positive)

---

##  Project Workflow

### Data Loading
```python
df = pd.read_csv("training.1600000.processed.noemoticon.csv", encoding="ISO-8859-1", names=columns)
```
- Maps sentiment labels: `4 → 1` (positive), `0 → 0` (negative).  
- Handles encoding issues and extracts text + sentiment columns.

###  Data Sampling
```python
df_small = df.sample(n=50000, random_state=42)
```
- Uses 50K random samples for faster training and experimentation.

###  TF-IDF Vectorization
```python
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,3))
```
- Converts cleaned tweets into numeric vectors capturing word importance.  
- Includes up to trigrams to better capture context.

###  Model Building
```python
model = Sequential([
    Dense(512, activation='relu'),
    Dropout(0.4),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
```
- Deep fully-connected neural network.  
- Uses dropout layers to prevent overfitting.  
- Final sigmoid neuron outputs probability of positive sentiment.

### Compilation and Training
```python
model.compile(optimizer=Adam(learning_rate=1e-4), loss='binary_crossentropy', metrics=['accuracy'])
early_stop = EarlyStopping(monitor='val_loss', patience=3)
```
- Uses **Adam optimizer** with lower learning rate for smoother convergence.  
- Implements **EarlyStopping** for optimal training duration.  
- Validation split = 0.1, batch size = 256, epochs = 15.

### Evaluation
- Accuracy, precision, recall, and F1-score metrics.  
- Confusion matrix and training curves.  
- Achieved **≈78.5% accuracy** on test data.

### Visualization
- **WordClouds** for positive and negative tweets.  
- **Training curves** for accuracy and loss progression.

###  Saving the Model
```python
model.save("sentiment140_tfidf_nn_model.h5")
```

---

## Results
| Metric | Score |
|--------|--------|
| Accuracy | ~78.5% |
| Precision | High for both classes |
| Recall | Balanced |
| Loss | Stable convergence (no overfitting) |

---

##  Why Dense Layers?
TF-IDF converts text into **flat numerical vectors**, so spatial or sequential relationships are lost.  
Dense (fully connected) layers are ideal here because they learn weighted relationships between features, rather than temporal dependencies.  


---

##  Requirements
```
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow
keras
nltk
wordcloud
```

---

##  How to Run
1. Clone or download this repository.  
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the notebook:
   ```bash
   jupyter notebook SentimentAnalysis2.ipynb
   ```
4. The trained model (`.h5` file) will be saved automatically.

---

##  Possible Improvements
- Use larger dataset sample (100K–200K).  
- Add batch normalization layers.  
- Use learning-rate scheduler.  
- Experiment with embeddings + LSTM or GRU for context understanding.  

---
