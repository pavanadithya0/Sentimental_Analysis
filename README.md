# Sentimental_Analysis
#Importing Libraires Required 

import pandas as pd
import numpy as np
import re
import os
import pickle

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#NLTK Download Resources
nltk.download("stopwords")
nltk.download("punkt")

#Loading Dataset

df = pd.read_csv(
    r"C:\Users\pavan\Downloads\archive (1)\training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    header=None
)

# Keep sentiment & tweet text
df = df[[0, 5]]
df.columns = ["sentiment", "text"]

# Convert labels: 0 → negative, 4 → positive
df["sentiment"] = df["sentiment"].replace({0: 0, 4: 1})

df.head()


#Text Cleaning Function


stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)

    words = text.split()

    # Keep negation words
    negations = {"not", "no", "never"}

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words or word in negations
    ]

    return " ".join(words)
df["clean_text"] = df["text"].apply(clean_text)
df.head()
#Train-Test Split

X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Unigrams + Bigrams

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)


#Model Evalution

y_pred = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

#Prediction Function

def predict_sentiment(tweet):
    cleaned = clean_text(tweet)
    vector = tfidf.transform([cleaned])
    pred = model.predict(vector)[0]
    return "Positive :)" if pred == 1 else "Negative :("
    
predict_sentiment("I love this product, it's amazing!")
predict_sentiment("Worst experience ever, totally disappointed")
predict_sentiment("I am not happy with this service")

with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)
#Verification

with open("sentiment_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    loaded_vectorizer = pickle.load(f)

def predict_loaded(tweet):
    cleaned = clean_text(tweet)
    vector = loaded_vectorizer.transform([cleaned])
    pred = loaded_model.predict(vector)[0]
    return "Positive :)" if pred == 1 else "Negative :("

predict_loaded("I love this product, it's amazing!")
predict_loaded("Worst experience ever, totally disappointed")




