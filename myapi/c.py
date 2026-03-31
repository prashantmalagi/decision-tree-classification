# ==============================
# 1. Import Libraries
# ==============================
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ==============================
# 2. Load Dataset
# ==============================
data = load_breast_cancer()

X = data.data
y = data.target


# ==============================
# 3. Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# PART A: Default Models
# ==============================

# -------- Model 1: Gini --------
model_gini = DecisionTreeClassifier(criterion='gini', random_state=42)
model_gini.fit(X_train, y_train)

y_pred_gini = model_gini.predict(X_test)

print("====== GINI MODEL ======")
print("Accuracy:", accuracy_score(y_test, y_pred_gini))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_gini))
print("Classification Report:\n", classification_report(y_test, y_pred_gini))


# -------- Model 2: Entropy --------
model_entropy = DecisionTreeClassifier(criterion='entropy', random_state=42)
model_entropy.fit(X_train, y_train)

y_pred_entropy = model_entropy.predict(X_test)

print("\n====== ENTROPY MODEL ======")
print("Accuracy:", accuracy_score(y_test, y_pred_entropy))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_entropy))
print("Classification Report:\n", classification_report(y_test, y_pred_entropy))


# ==============================
# PART B: Tuned Models
# ==============================

# -------- Model 3: Tuned Gini --------
model_gini_tuned = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

model_gini_tuned.fit(X_train, y_train)
y_pred_gini_tuned = model_gini_tuned.predict(X_test)

print("\n====== TUNED GINI MODEL ======")
print("Accuracy:", accuracy_score(y_test, y_pred_gini_tuned))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_gini_tuned))
print("Classification Report:\n", classification_report(y_test, y_pred_gini_tuned))


# -------- Model 4: Tuned Entropy --------
model_entropy_tuned = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

model_entropy_tuned.fit(X_train, y_train)
y_pred_entropy_tuned = model_entropy_tuned.predict(X_test)

print("\n====== TUNED ENTROPY MODEL ======")
print("Accuracy:", accuracy_score(y_test, y_pred_entropy_tuned))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_entropy_tuned))
print("Classification Report:\n", classification_report(y_test, y_pred_entropy_tuned))


# ==============================
# OPTIONAL: Confusion Matrix Graph
# ==============================
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred_entropy_tuned)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix (Tuned Entropy)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()