import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Dynamic path handling
base_path = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_path, 'insurance.csv')

# Load and handle categorical data
df = pd.read_csv(file_path)
df_encoded = pd.get_dummies(df, drop_first=True)

# Define features and target
X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
reg = LinearRegression()
reg.fit(X_train, y_train)

# Performance Evaluation
y_pred = reg.predict(X_test)
print("--- Linear Regression Performance ---")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, y_pred)}")
print(f"R-squared (R2) Score: {r2_score(y_test, y_pred)}")