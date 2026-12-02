
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Calculate feature importance
importance = model.feature_importances_

# Create DataFrame
results = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

results = results.sort_values(
    by="Importance",
    ascending=False
)

# Display results
print("RANDOM FOREST FEATURE IMPORTANCE")
print("--------------------------------")

print(results)

# Plot feature importance
plt.figure(figsize=(9, 5))

plt.barh(
    results["Feature"],
    results["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()
plt.grid(axis="x")
plt.tight_layout()
plt.show()
