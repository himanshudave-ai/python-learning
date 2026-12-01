
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import validation_curve, StratifiedKFold
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Define cross validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define parameter range
param_range = [1, 2, 3, 4, 5, 10, 15, 20]

# Calculate validation curve
train_scores, test_scores = validation_curve(
    model,
    X,
    y,
    param_name="max_depth",
    param_range=param_range,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

# Calculate mean scores
train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

# Display results
print("VALIDATION CURVE ANALYSIS")
print("-------------------------")

for i, depth in enumerate(param_range):
    print(
        "Max Depth:", depth,
        "| Training Accuracy:", round(train_mean[i] * 100, 2), "%",
        "| Validation Accuracy:", round(test_mean[i] * 100, 2), "%"
    )

# Plot validation curve
plt.figure(figsize=(9, 6))

plt.plot(
    param_range,
    train_mean,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    param_range,
    test_mean,
    marker="s",
    label="Validation Accuracy"
)

plt.title("Validation Curve - Random Forest")
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
