import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

# Dynamic path and encoding handling
base_path = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_path, 'spam.csv')

# Load dataset with correct encoding for text
df = pd.read_csv(file_path, encoding='latin-1')
df = df[['v1', 'v2']] # Selecting label and message columns
df.columns = ['label', 'message']

# Vectorize text data
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['message'])
y = df['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
nb = MultinomialNB()
nb.fit(X_train, y_train)

# Evaluation
y_pred = nb.predict(X_test)
print("--- Naive Bayes Results ---")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))