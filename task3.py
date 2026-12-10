import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

FILE_PATH = sys.argv[1] if len(sys.argv) > 1 else "bank-full.csv"

# 1. Load data (this file uses ";" as separator)
df = pd.read_csv(FILE_PATH, sep=";")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("\nTarget distribution (%):")
print((df["y"].value_counts(normalize=True) * 100).round(1))

# 2. Prepare data
# 'duration' (call length) is only known after the call is made, so it is
# removed to avoid data leakage.
df = df.drop(columns=["duration"])
X = pd.get_dummies(df.drop(columns="y"), drop_first=True)   # text -> numbers
y = (df["y"] == "yes").astype(int)                          # yes = 1, no = 0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build the Decision Tree Classifier
# class_weight="balanced" because only ~12% of customers said "yes"
model = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate
y_pred = model.predict(X_test)
print("\nAccuracy: {:.1f}%".format(accuracy_score(y_test, y_pred) * 100))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))

# 5. Output: decision tree (top 3 levels) + confusion matrix + top features
fig = plt.figure(figsize=(22, 17))
gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1])

ax_tree = fig.add_subplot(gs[0, :])
plot_tree(model, feature_names=X.columns, class_names=["No", "Yes"],
          max_depth=3, filled=True, rounded=True, impurity=False,
          proportion=True, fontsize=11, ax=ax_tree)
ax_tree.set_title("Decision Tree: Will the Customer Subscribe to a Term Deposit?",
                  fontsize=16)

ax_cm = fig.add_subplot(gs[1, 0])
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm,
            xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
ax_cm.set_title("Confusion Matrix", fontsize=14)
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")

ax_fi = fig.add_subplot(gs[1, 1])
importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance[importance > 0].sort_values().tail(8)
importance.plot(kind="barh", ax=ax_fi)
ax_fi.set_title("Most Important Features", fontsize=14)
ax_fi.set_xlabel("Importance")

plt.tight_layout()
plt.savefig("task3_output.png", dpi=130)
plt.show()
