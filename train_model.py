# =========================
# train_model.py (Final)
# =========================

# Import Libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, f1_score, recall_score
from sklearn.datasets import load_iris

sns.set(style='white')

# =========================
# Load Data
# =========================

# ✅ Use your exact dataset path
dataset_path = r"C:\Users\mohan\Desktop\data science naresh it\class work\CICD\iris.csv"

# Auto-create iris.csv if it doesn’t exist
if not os.path.exists(dataset_path):
    print("⚠️ iris.csv not found — creating it automatically...")
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df.to_csv(dataset_path, index=False)
    print(f"✅ iris.csv created at: {dataset_path}")

# Read the dataset
dataset = pd.read_csv(dataset_path)

# =========================
# Pre-processing
# =========================
dataset.columns = [colname.strip(" (cm)").replace(" ", "_") for colname in dataset.columns.tolist()]
features_names = dataset.columns.tolist()[:4]

# Feature Engineering
dataset["sepal_length_width_ratio"] = dataset["sepal_length"] / dataset["sepal_width"]
dataset["petal_length_width_ratio"] = dataset["petal_length"] / dataset["petal_width"]

# Select features
dataset = dataset[
    [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "sepal_length_width_ratio",
        "petal_length_width_ratio",
        "target",
    ]
]

# =========================
# Train / Test Split
# =========================
train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=44)

X_train = train_data.drop("target", axis=1).values.astype("float32")
y_train = train_data["target"].values.astype("int32")
X_test = test_data.drop("target", axis=1).values.astype("float32")
y_test = test_data["target"].values.astype("int32")

# =========================
# Logistic Regression
# =========================
logreg = LogisticRegression(C=0.0001, solver="lbfgs", max_iter=100, multi_class="multinomial")
logreg.fit(X_train, y_train)
predictions_lr = logreg.predict(X_test)

cm_lr = confusion_matrix(y_test, predictions_lr)
f1_lr = f1_score(y_test, predictions_lr, average="micro")
prec_lr = precision_score(y_test, predictions_lr, average="micro")
recall_lr = recall_score(y_test, predictions_lr, average="micro")

train_acc_lr = logreg.score(X_train, y_train) * 100
test_acc_lr = logreg.score(X_test, y_test) * 100

# =========================
# Random Forest
# =========================
rf_reg = RandomForestRegressor(random_state=42)
rf_reg.fit(X_train, y_train)
predictions_rf = rf_reg.predict(X_test)
predictions_rf_class = np.round(predictions_rf).astype(int)

f1_rf = f1_score(y_test, predictions_rf_class, average="micro")
prec_rf = precision_score(y_test, predictions_rf_class, average="micro")
recall_rf = recall_score(y_test, predictions_rf_class, average="micro")

train_acc_rf = rf_reg.score(X_train, y_train) * 100
test_acc_rf = rf_reg.score(X_test, y_test) * 100

# =========================
# Confusion Matrix Function
# =========================
def plot_cm(cm, target_name, title="Confusion Matrix", normalize=True):
    accuracy = np.trace(cm) / float(np.sum(cm))
    misclass = 1 - accuracy
    cmap = plt.get_cmap("Blues")
    plt.figure(figsize=(12, 8))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()
    if target_name is not None:
        tick_marks = np.arange(len(target_name))
        plt.xticks(tick_marks, target_name, rotation=45)
        plt.yticks(tick_marks, target_name)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    thresh = cm.max() / 1.5 if normalize else cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j,
            i,
            "{:0.3f}".format(cm[i, j]),
            horizontalalignment="center",
            color="white" if cm[i, j] > thresh else "black",
        )

    plt.tight_layout()
    plt.ylabel("True Label")
    plt.xlabel(f"Predicted Label\naccuracy={accuracy:.4f}; misclass={misclass:.4f}")
    plt.savefig("ConfusionMatrix.png", dpi=120)
    plt.show()


target_name = np.array(["setosa", "versicolor", "virginica"])
plot_cm(cm_lr, target_name, title="Confusion Matrix (Logistic Regression)", normalize=True)

# =========================
# Feature Importance Plot
# =========================
importances = rf_reg.feature_importances_
labels = dataset.columns[:-1]
feature_df = pd.DataFrame(list(zip(labels, importances)), columns=["feature", "importance"])
features = feature_df.sort_values(by="importance", ascending=False)

plt.figure(figsize=(12, 6))
ax = sns.barplot(x="importance", y="feature", data=features)
ax.set_xlabel("Importance", fontsize=14)
ax.set_ylabel("Feature", fontsize=14)
ax.set_title("Random Forest Feature Importances", fontsize=12)
plt.tight_layout()
plt.show()
plt.savefig("FeatureImportance.png")

# =========================
# Save Scores
# =========================
with open("scores.txt", "w") as score:
    score.write("Random Forest Train Accuracy: %2.1f%%\n" % train_acc_rf)
    score.write("Random Forest Test Accuracy: %2.1f%%\n" % test_acc_rf)
    score.write("F1 Score: %2.1f%%\n" % f1_rf)
    score.write("Recall Score: %2.1f%%\n" % recall_rf)
    score.write("Precision Score: %2.1f%%\n" % prec_rf)
    score.write("\n\n")
    score.write("Logistic Regression Train Accuracy: %2.1f%%\n" % train_acc_lr)
    score.write("Logistic Regression Test Accuracy: %2.1f%%\n" % test_acc_lr)
    score.write("F1 Score: %2.1f%%\n" % f1_lr)
    score.write("Recall Score: %2.1f%%\n" % recall_lr)
    score.write("Precision Score: %2.1f%%\n" % prec_lr)

print(" Training complete!")
print("   • ConfusionMatrix.png")
print("   • FeatureImportance.png")
print("   • scores.txt")
