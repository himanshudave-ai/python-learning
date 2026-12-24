
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# STEP 1: Generate Dataset
X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

# STEP 2: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 3: Original Data Model
original_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

original_model.fit(X_train, y_train)

original_predictions = original_model.predict(X_test)

original_accuracy = accuracy_score(
    y_test, original_predictions
)

# STEP 4: PCA Models
component_counts = [2, 4, 6, 8]
accuracies = []

for n in component_counts:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n)),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    accuracies.append(accuracy * 100)

    print(f"PCA Components: {n}")
    print(f"Classification Accuracy: {accuracy * 100:.2f}%")
    print("----------------------------")

# STEP 5: Display Original Accuracy
print("\nORIGINAL DATA ACCURACY")
print(f"{original_accuracy * 100:.2f}%")

# STEP 6: Visualize Comparison
labels = ["Original"] + [str(n) for n in component_counts]
scores = [original_accuracy * 100] + accuracies

plt.figure(figsize=(10, 6))

plt.bar(labels, scores)

plt.xlabel("Data Configuration")
plt.ylabel("Classification Accuracy (%)")
plt.title("Original Data vs PCA Classification Accuracy")

plt.ylim(0, 105)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

print("\nPCA Classification Comparison Completed Successfully!")
