import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Dynamic path handling
base_path = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_path, 'Iris.csv')

# Load dataset and define features/target
df = pd.read_csv(file_path)
X = df.drop(['Id', 'Species'], axis=1)
y = df['Species']

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model initialization and training
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)

# Evaluation
y_pred = clf.predict(X_test)
print("--- Decision Tree Results ---")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))