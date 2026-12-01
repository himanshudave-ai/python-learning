
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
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

# Define Stratified K-Fold
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Perform cross validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=skf,
    scoring="accuracy"
)

# Display results
print("STRATIFIED K-FOLD CROSS VALIDATION")
print("----------------------------------")

for i, score in enumerate(scores, start=1):
    print(
        "Fold", i,
        "Accuracy:", round(score * 100, 2), "%"
    )

print("\nMean Accuracy:",
      round(np.mean(scores) * 100, 2), "%")

print("Standard Deviation:",
      round(np.std(scores) * 100, 2), "%")

print("\nStratified Cross Validation Completed!")
