
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, KFold
import numpy as np

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Define K-Fold cross validation
kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Perform cross validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold,
    scoring="accuracy"
)

# Display results
print("CROSS VALIDATION ANALYSIS")
print("-------------------------")

for i, score in enumerate(scores, start=1):
    print("Fold", i, "Accuracy:", round(score * 100, 2), "%")

print("\nMean Accuracy:",
      round(np.mean(scores) * 100, 2), "%")

print("Standard Deviation:",
      round(np.std(scores) * 100, 2), "%")

print("\nCross Validation Completed!")
