# Machine Learning Tasks

## 🧠 Task 1: Iris Classification using Decision Tree

### 📊 Dataset Nature  
The Iris dataset is a multi-class classification problem used to identify three species of flowers based on four numerical features: Sepal length, Sepal width, Petal length, and Petal width.  
It is considered a standard learning phase example.

### ⚙️ Algorithm Logic (Decision Tree)  
Classification is a two-step process:
- Learning Step (Training)
- Classification Step (Testing)

We selected the Decision Tree Classifier because it builds a model using logical rules based on Information Gain, making it highly effective for multi-class classification problems like Iris.

### 📈 Evaluation  
We use a Confusion Matrix to visualize correct and incorrect predictions across the three flower species.

---

## 🧠 Task 2: Diabetes Prediction using k-Nearest Neighbors (k-NN)

### 📊 Dataset Nature  
This is a binary classification problem using the Pima Indians Diabetes Dataset.  
It includes medical features such as Glucose level, BMI, and Age.

The goal is to predict:
- 1 → Diabetic
- 0 → Non-diabetic

### ⚙️ Algorithm Logic (k-NN)  
k-NN is a supervised learning algorithm that:
- Computes the Euclidean distance between data points  
- Classifies based on the majority class among nearest neighbors  

We selected k = 5 neighbors.

### 📈 Evaluation  
We generate a Classification Report to measure:
- Precision  
- Recall  
- F1-score  

---

## 🧠 Task 3: SMS Spam Detection using Naive Bayes

### 📊 Dataset Nature  
This dataset contains text messages labeled as:
- Spam
- Ham (Not Spam)

Since the data is textual, we use CountVectorizer to convert text into numerical features.

### ⚙️ Algorithm Logic (Naive Bayes)  
Naive Bayes is widely used for text classification because:
- It is based on probability theory  
- Works efficiently with high-dimensional data  

It predicts the class based on the probability of words appearing in each category.

### 📈 Evaluation  
We use a Confusion Matrix to:
- Verify spam detection accuracy  
- Ensure important ham messages are not misclassified  

---

## 🧠 Task 4: Insurance Cost Prediction using Linear Regression

### 📊 Dataset Nature  
This task is a regression problem, where we predict a continuous value:
- Medical Insurance Charges

Features include:
- Age  
- BMI  
- Smoker status  

### ⚙️ Algorithm Logic (Linear Regression)  
Linear Regression finds the best-fitting line that models the relationship between input features and the target variable.

Equation:
y = β0 + β1x1 + β2x2 + ... + βnxn

### 📈 Evaluation  
We evaluate the model using:
- Mean Squared Error (MSE) → Measures prediction error  
- R-squared (R² Score) → Measures how well the model fits the data  
