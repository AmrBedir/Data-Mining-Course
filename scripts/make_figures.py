"""Generate README figures for the Data-Mining-Course repo.
Usage (from the repo root): python scripts/make_figures.py .
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

warnings.filterwarnings("ignore")

ROOT = sys.argv[1]
OUT = os.path.join(ROOT, "assets")
os.makedirs(OUT, exist_ok=True)
FP = os.path.join(ROOT, "final-project")

# Reference palette (light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e0"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#f3f7fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("saved", name)


def plot_cm(ax, cm, labels, title, subtitle):
    ax.imshow(cm, cmap=SEQ, vmin=0)
    thresh = cm.max() * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=13,
                    fontweight="bold", color="white" if cm[i, j] > thresh else INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{title}\n", loc="left")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


# ---------- Final project models (same setup as each app.py) ----------
results = {}

df = pd.read_csv(os.path.join(FP, "01_Iris_Decision_Tree", "Iris.csv"))
X, y = df.drop(["Id", "Species"], axis=1), df["Species"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
clf = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
p = clf.predict(Xte)
labs = sorted(y.unique())
results["iris"] = (confusion_matrix(yte, p, labels=labs), [l.replace("Iris-", "") for l in labs],
                   accuracy_score(yte, p))

df = pd.read_csv(os.path.join(FP, "02_Diabetes_KNN", "diabetes.csv"))
X, y = df.drop("Outcome", axis=1), df["Outcome"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
p = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr).predict(Xte)
results["diabetes"] = (confusion_matrix(yte, p), ["Non-diabetic", "Diabetic"], accuracy_score(yte, p))

df = pd.read_csv(os.path.join(FP, "03_SMS_Spam_Naive_Bayes", "spam.csv"), encoding="latin-1")
df = df[["v1", "v2"]]
df.columns = ["label", "message"]
X = CountVectorizer().fit_transform(df["message"])
Xtr, Xte, ytr, yte = train_test_split(X, df["label"], test_size=0.2, random_state=42)
p = MultinomialNB().fit(Xtr, ytr).predict(Xte)
results["spam"] = (confusion_matrix(yte, p, labels=["ham", "spam"]), ["Ham", "Spam"], accuracy_score(yte, p))

df = pd.read_csv(os.path.join(FP, "04_Insurance_Linear_Regression", "insurance.csv"))
de = pd.get_dummies(df, drop_first=True)
X, y = de.drop("charges", axis=1), de["charges"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
p = LinearRegression().fit(Xtr, ytr).predict(Xte)
smoker = df.loc[yte.index, "smoker"] == "yes"
results["insurance"] = (yte.values, p, smoker.values, r2_score(yte, p))

SUB = {
    "iris": "Decision Tree · accuracy {:.2f}",
    "diabetes": "k-NN (k=5) · accuracy {:.2f}",
    "spam": "Multinomial Naive Bayes · accuracy {:.2f}",
}
TITLE = {"iris": "Iris species", "diabetes": "Diabetes prediction", "spam": "SMS spam detection"}


def plot_insurance(ax):
    yt, yp, sm, r2 = results["insurance"]
    lim = [0, max(yt.max(), yp.max()) * 1.05]
    ax.plot(lim, lim, color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.text(lim[1] * 0.97, lim[1] * 0.90, "perfect prediction", color=MUTED, fontsize=9, ha="right")
    ax.scatter(yt[~sm], yp[~sm], s=26, color=BLUE, edgecolor=SURFACE, lw=0.8, label="Non-smoker", zorder=2)
    ax.scatter(yt[sm], yp[sm], s=26, color=ORANGE, edgecolor=SURFACE, lw=0.8, label="Smoker", zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(min(0, yp.min() * 1.1), lim[1])
    ax.xaxis.set_major_formatter(lambda v, _: f"${v/1000:.0f}k")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v/1000:.0f}k")
    ax.set_xlabel("Actual charges")
    ax.set_ylabel("Predicted charges")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Insurance cost\n", loc="left")
    ax.text(0, 1.02, f"Linear Regression · R² {r2:.2f}", transform=ax.transAxes, color=INK2, fontsize=10)


# Individual figures
for k in ["iris", "diabetes", "spam"]:
    cm, labels, acc = results[k]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    plot_cm(ax, cm, labels, TITLE[k], SUB[k].format(acc))
    save(fig, f"{k}_confusion_matrix.png")
fig, ax = plt.subplots(figsize=(6.4, 4.8))
plot_insurance(ax)
save(fig, "insurance_actual_vs_predicted.png")

# Combined 2x2 overview
fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
for ax, k in zip(axes.flat[:3], ["iris", "diabetes", "spam"]):
    cm, labels, acc = results[k]
    plot_cm(ax, cm, labels, TITLE[k], SUB[k].format(acc))
plot_insurance(axes.flat[3])
fig.suptitle("Final project results", x=0.06, ha="left", fontsize=18, fontweight="bold", color=INK)
fig.text(0.06, 0.945, "Test set = 20% of each dataset (random_state=42)", color=INK2, fontsize=11)
fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.88)
save(fig, "final_project_results.png")

# ---------- Apriori on Store Dataset (same params as notebook 07) ----------
store = pd.read_csv(os.path.join(ROOT, "data", "Store Dataset.csv"), header=None)
tx = [[str(v) for v in row if pd.notna(v)] for row in store.values]
te = TransactionEncoder()
basket = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
fi = apriori(basket, min_support=0.0045, use_colnames=True, max_len=2)
rules = association_rules(fi, metric="lift", min_threshold=3)
rules = rules[rules["confidence"] > 0.2].copy()
rules["rule"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s))) + "  →  " + \
    rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
top = rules.sort_values("lift", ascending=True).tail(8)
fig, ax = plt.subplots(figsize=(9, 4.6))
bars = ax.barh(top["rule"], top["lift"], color=BLUE, height=0.6)
for b, (lift, conf, sup) in zip(bars, top[["lift", "confidence", "support"]].values):
    ax.text(b.get_width() + 0.08, b.get_y() + b.get_height() / 2,
            f"lift {lift:.2f} · conf {conf:.0%} · supp {sup:.2%}", va="center", fontsize=9, color=INK2)
ax.set_xlim(0, top["lift"].max() * 1.55)
ax.set_xlabel("Lift")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_title("Strongest association rules in the store transactions\n", loc="left")
ax.text(0, 1.02, f"Apriori · {len(tx):,} baskets · min support 0.45% · lift ≥ 3 · confidence > 20%",
        transform=ax.transAxes, color=INK2, fontsize=10)
save(fig, "apriori_store_rules.png")

# ---------- Missing values: imputation strategies ----------
mv = pd.read_table(os.path.join(ROOT, "data", "dataset1withmissing.txt"))
yv = mv["y"]
miss = yv.isna()
idx = np.arange(len(yv))
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(idx, yv, color=BLUE, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2, label="Observed", zorder=2)
ff = yv.ffill()
mean_val = yv.mean()
ax.scatter(idx[miss], ff[miss], s=90, marker="s", color=ORANGE, edgecolor=SURFACE, lw=1.5,
           label="fillna(method='ffill')", zorder=3)
ax.scatter(idx[miss], [mean_val] * miss.sum(), s=110, marker="D", color=AQUA, edgecolor=SURFACE, lw=1.5,
           label=f"fillna(mean = {mean_val:.1f})", zorder=3)
for i in idx[miss]:
    ax.axvline(i, color=GRID, lw=6, zorder=0)
ax.set_xlabel("Row")
ax.set_xticks(range(0, len(yv), 2))
ax.set_ylabel("y")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", ncols=3, bbox_to_anchor=(0, -0.18))
ax.set_title("Filling the gaps in column y\n", loc="left")
ax.text(0, 1.03, f"{len(mv)} rows · {int(miss.sum())} missing values in y (shaded) · two of the strategies from notebook 01",
        transform=ax.transAxes, color=INK2, fontsize=10)
save(fig, "missing_values_strategies.png")

# ---------- Course roadmap ----------
steps = [
    ("1", "Python basics", "Inputs, DataFrames,\nreading files"),
    ("2", "Preprocessing", "Missing values,\nencoding"),
    ("3", "Classification", "k-NN, Naive Bayes,\nDecision Tree"),
    ("4", "Regression", "Linear\nRegression"),
    ("5", "Ensembles", "Bagging, Boosting,\nStacking"),
    ("6", "Association rules", "Apriori,\nFP-Growth"),
    ("7", "Clustering", "K-Means,\nelbow & silhouette"),
]
fig, ax = plt.subplots(figsize=(16, 2.9))
ax.set_xlim(0, len(steps) * 2)
ax.set_ylim(0, 2.9)
ax.axis("off")
for i, (n, t, d) in enumerate(steps):
    x = i * 2 + 0.12
    ax.add_patch(FancyBboxPatch((x, 0.25), 1.76, 2.2, boxstyle="round,pad=0,rounding_size=0.14",
                                fc="white", ec=GRID, lw=1.2))
    ax.add_patch(plt.Circle((x + 0.3, 2.05), 0.19, color=BLUE))
    ax.text(x + 0.3, 2.05, n, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    ax.text(x + 0.14, 1.45, t, fontsize=11, fontweight="bold", color=INK, va="center")
    ax.text(x + 0.14, 0.85, d, fontsize=9.5, color=INK2, va="center", linespacing=1.4)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 1.98, 1.35), xytext=(x + 1.8, 1.35),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
ax.text(0.12, 2.75, "Course roadmap", fontsize=15, fontweight="bold", color=INK)
save(fig, "course_roadmap.png")

# ---------- Banner (1280x640, also usable as GitHub social preview) ----------
fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
fig.patch.set_facecolor("#0d366b")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 12.8)
ax.set_ylim(0, 6.4)
ax.axis("off")
rng = np.random.default_rng(7)
# decorative clustered points (K-Means feel) on the right
centers = [(9.6, 4.4), (11.2, 2.6), (8.9, 1.8)]
cols = ["#86b6ef", "#eb6834", "#1baf7a"]
for (cx, cy), c in zip(centers, cols):
    pts = rng.normal([cx, cy], 0.42, size=(55, 2))
    ax.scatter(pts[:, 0], pts[:, 1], s=46, color=c, alpha=0.85, edgecolor="#0d366b", lw=1)
    ax.scatter([cx], [cy], s=260, marker="X", color="white", edgecolor="#0d366b", lw=1.5)
ax.text(0.8, 4.35, "Data Mining Course", fontsize=48, fontweight="bold", color="white")
ax.text(0.82, 3.6, "4th Year · University Coursework", fontsize=20, color="#cde2fb")
ax.text(0.82, 2.55, "Notebooks · Section tasks · ML final project", fontsize=16, color="#b7d3f6")
ax.text(0.82, 2.0, "pandas  ·  scikit-learn  ·  mlxtend", fontsize=16, color="#b7d3f6")
ax.text(0.82, 0.8, "Shared free for fellow students", fontsize=14, color="#86b6ef", style="italic")
fig.savefig(os.path.join(OUT, "banner.png"), dpi=100, facecolor=fig.get_facecolor())
plt.close(fig)
print("saved banner.png")
