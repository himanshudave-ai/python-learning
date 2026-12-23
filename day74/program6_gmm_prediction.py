
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Training Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Train GMM Model
model = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42
)

model.fit(X)

# STEP 3: Predict Training Labels
labels = model.predict(X)

# STEP 4: Create New Data Points
new_points = [
    [-8.5, 7.0],
    [-2.5, 9.0],
    [4.8, 2.0],
    [-7.0, -7.0],
    [0.0, 0.0]
]

# STEP 5: Predict New Data Clusters
predictions = model.predict(new_points)

print("GMM NEW DATA PREDICTIONS")
print("------------------------")

for point, cluster in zip(new_points, predictions):
    print(f"Point {point} --> Cluster {cluster}")

# STEP 6: Calculate Prediction Probabilities
probabilities = model.predict_proba(new_points)

print("\nPREDICTION PROBABILITIES")
print("-----------------------")

for point, probability in zip(new_points, probabilities):
    print(f"\nPoint: {point}")
    print("Probabilities:", probability.round(3))
    print("Confidence:", round(max(probability) * 100, 2), "%")

# STEP 7: Visualize Results
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black",
    alpha=0.6,
    label="Training Data"
)

plt.scatter(
    [p[0] for p in new_points],
    [p[1] for p in new_points],
    color="red",
    marker="*",
    s=250,
    edgecolors="black",
    label="New Data Points"
)

plt.title("GMM New Data Prediction")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nGMM Prediction Completed Successfully!")
