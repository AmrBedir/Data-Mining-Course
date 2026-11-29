# Data Mining Course 🧠📊

Coursework from the **Data Mining** course (4th year, Faculty of Computers): lab notebooks, section tasks, and a final project that applies classic machine-learning algorithms to real datasets with **Python**, **pandas**, **scikit-learn**, and **mlxtend**.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)

---

## 📁 Repository Structure

```
Data-Mining-Course/
├── notebooks/        # Lab notebooks, one per topic
├── section-tasks/    # Python + pandas section exercises
├── final-project/    # 4 end-to-end ML tasks (each with its own app.py + dataset)
├── colab/            # Full sections notebook from Google Colab (tasks, quizzes, K-Means)
├── data/             # Datasets used by the notebooks and section tasks
└── requirements.txt
```

## 📓 Lab Notebooks

| # | Notebook | Topic | Dataset |
|---|----------|-------|---------|
| 01 | [Missing Values](notebooks/01_Missing_Values.ipynb) | Detecting & handling missing data (`dropna`, `fillna`, ffill/bfill, mean/median/mode) | `dataset1withmissing.txt` |
| 02 | [Naive Bayes & Preprocessing](notebooks/02_Naive_Bayes_Preprocessing.ipynb) | Label encoding, Gaussian Naive Bayes, KNN | `kn-data.xlsx`, `nb-data.xlsx` |
| 03 | [KNN Classifier](notebooks/03_KNN_Classifier_Diabetes.ipynb) | k-Nearest Neighbors classification | Pima Indians Diabetes |
| 04 | [Decision Tree](notebooks/04_Decision_Tree_Classification.ipynb) | Decision Tree classification | Pima Indians Diabetes |
| 05 | [Linear Regression](notebooks/05_Linear_Regression.ipynb) | Simple linear regression | In-notebook data |
| 06 | [Ensemble Learning](notebooks/06_Ensemble_Learning.ipynb) | Bagging, Random Forest, AdaBoost, Stacking | Breast Cancer (scikit-learn) |
| 07 | [Apriori: Store Data](notebooks/07_Apriori_Store_Data.ipynb) | Association rules with Apriori | `Store Dataset.csv` |
| 08 | [Apriori & FP-Growth](notebooks/08_Frequent_Itemsets_Apriori_FP_Growth.ipynb) | Frequent itemsets with mlxtend | In-notebook transactions |

## 🧩 Section Tasks

| Task | Description |
|------|-------------|
| [TASK_01_01](section-tasks/TASK_01_01.py) | Employee bonus calculator (conditionals + input) |
| [TASK_01_02](section-tasks/TASK_01_02.py) | Financial Health Index (FHI) status |
| [TASK_01_03](section-tasks/TASK_01_03.py) | Inventory DataFrame: sample, sort, query, head |
| [TASK_02_01](section-tasks/TASK_02_01.py) | Partial CSV loading (`nrows`, `usecols`) + iteration |
| [TASK_02_02](section-tasks/TASK_02_02.py) | Parsing a messy whitespace-delimited log file with missing markers |

## 🚀 Final Project: Machine Learning Tasks

Full write-up: [final-project/README.md](final-project/README.md)

| # | Task | Algorithm | Type | Result |
|---|------|-----------|------|--------|
| 1 | [Iris Species](final-project/01_Iris_Decision_Tree/app.py) | Decision Tree | Multi-class classification | Accuracy **1.00** |
| 2 | [Diabetes Prediction](final-project/02_Diabetes_KNN/app.py) | k-NN (k=5) | Binary classification | Accuracy **0.66** |
| 3 | [SMS Spam Detection](final-project/03_SMS_Spam_Naive_Bayes/app.py) | Multinomial Naive Bayes + CountVectorizer | Text classification | Accuracy **0.98** |
| 4 | [Insurance Cost](final-project/04_Insurance_Linear_Regression/app.py) | Linear Regression | Regression | R² **0.78** |

## ☁️ Colab Notebook

[`colab/Data_Mining_Sections_Colab.ipynb`](colab/Data_Mining_Sections_Colab.ipynb) has all section work in one place: Python basics, missing values, Apriori, a SQLite + pandas quiz, the four project tasks, **K-Means clustering** (elbow method + silhouette score), and the 2 May quiz.

> In Colab, upload the needed CSV files into the session first. They come from `data/` and `final-project/`.
> The K-Means section uses the **Mall Customers** dataset ([Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)), saved as `Mall_Customers.csv`. One classification cell reads a `data.csv` file that isn't included in this repo.

## ⚙️ Getting Started

```bash
git clone https://github.com/AmrBedir/Data-Mining-Course.git
cd Data-Mining-Course
pip install -r requirements.txt

# Run a final-project task
python final-project/03_SMS_Spam_Naive_Bayes/app.py

# Open the notebooks
jupyter notebook notebooks/
```

## 📚 Datasets

- [Iris Species](https://www.kaggle.com/datasets/uciml/iris)
- [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- [Mall Customers](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

Datasets belong to their original authors and are included for educational use only.

---

**Author:** [Amr Bedir](https://github.com/AmrBedir)
