import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Dynamic path handling
base_path = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_path, 'diabetes.csv')

# Load dataset
df = pd.read_csv(file_path)
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model initialization (k=5)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Evaluation
y_pred = knn.predict(X_test)
print("--- k-NN Results ---")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))