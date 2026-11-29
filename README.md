<p align="center">
  <img src="assets/banner.png" alt="Data Mining Course" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/mlxtend-Association%20Rules-2a78d6" alt="mlxtend">
  <img src="https://img.shields.io/github/license/AmrBedir/Data-Mining-Course?color=1baf7a" alt="License">
  <a href="https://colab.research.google.com/github/AmrBedir/Data-Mining-Course/blob/main/colab/Data_Mining_Sections_Colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

# Data Mining Course 🧠📊

This is everything I did in the **Data Mining** course in my **4th year of college**: lab notebooks, section tasks, quizzes, and the final machine-learning project, cleaned up and organized in one place.

I'm sharing it so that fellow students taking the course after me can learn from it, practice with it, and build on it. 💙

<div dir="rtl">

### 🤍 كلمة قبل ما تبدأ

الريبو دي فيها شغلي كله في مادة **Data Mining** في **سنة رابعة** في الكلية: النوتبوكس بتاعة المحاضرات، تاسكات السكاشن، الكويزات، ومشروع المادة النهائي.

نشرتها **كمساهمة مني لزمايلي الطلبة** وأي حد هياخد المادة بعدنا، عشان تكون مرجع سهل ومرتب يساعدهم يفهموا ويذاكروا ويطبّقوا.

ونيتي إنها تكون **صدقة جارية** عني. لو استفدت منها، متنساش تدعيلي بدعوة حلوة 🤲

</div>

---

## 🙏 Acknowledgment / شكر وتقدير

Special thanks to **Dr. Mohamed El-Barbeer**, the course instructor, for his effort and clear explanations throughout the semester. This work wouldn't exist without his teaching.

<div dir="rtl">

كل الشكر والتقدير لـ **دكتور محمد البربير**، مدرس المادة، على مجهوده وشرحه طول الترم. كل اللي هنا ده نتيجة شرحه وتعبه معانا. جزاه الله عنا كل خير. 🌹

</div>

---

## 📑 Table of Contents

- [Course Roadmap](#-course-roadmap)
- [Repository Structure](#-repository-structure)
- [Lab Notebooks](#-lab-notebooks)
- [Section Tasks](#-section-tasks)
- [Final Project](#-final-project-machine-learning-tasks)
- [Colab Notebook](#️-colab-notebook)
- [Getting Started](#️-getting-started)
- [Datasets](#-datasets)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🗺️ Course Roadmap

The course moves from Python basics to data preprocessing, then through the main families of data-mining algorithms:

<p align="center">
  <img src="assets/course_roadmap.png" alt="Course roadmap" width="100%">
</p>

## 📁 Repository Structure

```
Data-Mining-Course/
├── notebooks/          # Lab notebooks, one per topic (01 → 08)
├── section-tasks/      # Python + pandas section exercises
├── final-project/      # 4 end-to-end ML tasks (each with app.py + dataset)
│   ├── 01_Iris_Decision_Tree/
│   ├── 02_Diabetes_KNN/
│   ├── 03_SMS_Spam_Naive_Bayes/
│   └── 04_Insurance_Linear_Regression/
├── colab/              # Full sections notebook from Google Colab
├── data/               # Datasets used by the notebooks and section tasks
├── assets/             # Images used in this README
├── scripts/            # make_figures.py, which regenerates the images in assets/
└── requirements.txt
```

## 📓 Lab Notebooks

| # | Notebook | What you'll learn | Dataset |
|---|----------|-------------------|---------|
| 01 | [Missing Values](notebooks/01_Missing_Values.ipynb) | Detect missing data and handle it with `dropna`, a constant, ffill/bfill, mean/median/mode | `dataset1withmissing.txt` |
| 02 | [Naive Bayes & Preprocessing](notebooks/02_Naive_Bayes_Preprocessing.ipynb) | Label encoding, Gaussian Naive Bayes, KNN on categorical data | `kn-data.xlsx`, `nb-data.xlsx` |
| 03 | [KNN Classifier](notebooks/03_KNN_Classifier_Diabetes.ipynb) | k-Nearest Neighbors classification and accuracy | Pima Indians Diabetes |
| 04 | [Decision Tree](notebooks/04_Decision_Tree_Classification.ipynb) | Decision Tree classification | Pima Indians Diabetes |
| 05 | [Linear Regression](notebooks/05_Linear_Regression.ipynb) | Simple linear regression with NumPy + scikit-learn | In-notebook data |
| 06 | [Ensemble Learning](notebooks/06_Ensemble_Learning.ipynb) | Bagging, Random Forest, AdaBoost, Stacking | Breast Cancer (scikit-learn) |
| 07 | [Apriori: Store Data](notebooks/07_Apriori_Store_Data.ipynb) | Market-basket analysis and association rules | `Store Dataset.csv` |
| 08 | [Apriori & FP-Growth](notebooks/08_Frequent_Itemsets_Apriori_FP_Growth.ipynb) | Frequent itemsets with mlxtend, Apriori vs FP-Growth | In-notebook transactions |

### Example: handling missing values (Notebook 01)

There are several ways to deal with the gaps in a column: forward-fill copies the previous value, while mean-fill uses one value for every gap.

<p align="center">
  <img src="assets/missing_values_strategies.png" alt="Missing values strategies" width="80%">
</p>

### Example: association rules on 7,501 store baskets (Notebook 07)

Apriori finds the products that are bought together far more often than chance. A **lift** above 1 means a real association.

<p align="center">
  <img src="assets/apriori_store_rules.png" alt="Apriori association rules" width="85%">
</p>

## 🧩 Section Tasks

| Task | Description | Concepts |
|------|-------------|----------|
| [TASK_01_01](section-tasks/TASK_01_01.py) | Employee bonus calculator | `input()`, `if/elif`, f-strings |
| [TASK_01_02](section-tasks/TASK_01_02.py) | Financial Health Index (FHI) status | Formulas, conditionals |
| [TASK_01_03](section-tasks/TASK_01_03.py) | Inventory DataFrame | `sample`, `sort_values`, `query`, `head` |
| [TASK_02_01](section-tasks/TASK_02_01.py) | Partial CSV loading + iteration | `nrows`, `usecols`, `iterrows` |
| [TASK_02_02](section-tasks/TASK_02_02.py) | Parsing a messy hardware log file | `skiprows`, `skipfooter`, `na_values`, `fillna` |

```bash
python section-tasks/TASK_02_02.py
```

## 🚀 Final Project: Machine Learning Tasks

Four classic problems, four algorithms. Each folder holds its dataset and an `app.py` you can run directly.
Full write-up (dataset, algorithm logic, evaluation): **[final-project/README.md](final-project/README.md)**

| # | Task | Algorithm | Type | Result |
|---|------|-----------|------|--------|
| 1 | [Iris Species](final-project/01_Iris_Decision_Tree/app.py) | Decision Tree | Multi-class classification | Accuracy **1.00** |
| 2 | [Diabetes Prediction](final-project/02_Diabetes_KNN/app.py) | k-NN (k=5) | Binary classification | Accuracy **0.66** |
| 3 | [SMS Spam Detection](final-project/03_SMS_Spam_Naive_Bayes/app.py) | Multinomial Naive Bayes + CountVectorizer | Text classification | Accuracy **0.98** |
| 4 | [Insurance Cost](final-project/04_Insurance_Linear_Regression/app.py) | Linear Regression | Regression | R² **0.78** |

<p align="center">
  <img src="assets/final_project_results.png" alt="Final project results" width="90%">
</p>

## ☁️ Colab Notebook

[`colab/Data_Mining_Sections_Colab.ipynb`](colab/Data_Mining_Sections_Colab.ipynb) has all the section work in one notebook:

- **Section 1–2:** Python basics and reading files with pandas
- **Section 3:** Missing values (explained in Arabic comments)
- **Section 4:** Apriori and association rules
- **Section 5 Quiz:** SQLite + pandas + matplotlib
- **18 April tasks:** the four final-project tasks
- **Section 10:** K-Means clustering (elbow method + silhouette score)
- **2 May Quiz:** Linear Regression and Apriori

<a href="https://colab.research.google.com/github/AmrBedir/Data-Mining-Course/blob/main/colab/Data_Mining_Sections_Colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>

> **Note:** In Colab, upload the CSV files a cell needs into the session first. They come from `data/` and `final-project/`.
> The K-Means section uses the **Mall Customers** dataset ([Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)), saved as `Mall_Customers.csv`. One classification cell reads a `data.csv` file that isn't included in this repo.

## ⚙️ Getting Started

**1. Clone the repo**

```bash
git clone https://github.com/AmrBedir/Data-Mining-Course.git
cd Data-Mining-Course
```

**2. (Optional) Create a virtual environment**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

**3. Install the requirements**

```bash
pip install -r requirements.txt
```

**4. Run something**

```bash
# A final-project task
python final-project/03_SMS_Spam_Naive_Bayes/app.py

# The lab notebooks
jupyter notebook notebooks/

# Regenerate the README images
python scripts/make_figures.py .
```

## 📚 Datasets

| Dataset | Used in | Source |
|---------|---------|--------|
| Iris Species | Final project 1 | [Kaggle](https://www.kaggle.com/datasets/uciml/iris) |
| Pima Indians Diabetes | Notebooks 03–04, final project 2 | [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) |
| SMS Spam Collection | Final project 3 | [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) |
| Medical Cost Personal | Final project 4 | [Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance) |
| Store transactions | Notebook 07 | Course material |
| Mall Customers | Colab: K-Means | [Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) (not included) |

Datasets belong to their original authors and are included for educational use only.

## 🤝 Contributing

Found a mistake, or have a better solution or explanation? Contributions from fellow students are very welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

If this repo helped you, give it a ⭐ so more students can find it.

## 📄 License

The code is released under the [MIT License](LICENSE). Datasets keep their original licenses.

---

<p align="center">
  Made with 💙 by <a href="https://github.com/AmrBedir">Amr Bedir</a>, for every student who comes after.
</p>
