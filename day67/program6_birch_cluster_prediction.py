
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
import numpy as np

# STEP 1: Generate Training Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Train BIRCH Model
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

model.fit(X)

# STEP 3: Create New Data Points
new_points = np.array([
    [-8, 7],
    [-2, 9],
    [5, 2],
    [-7, -7],
    [0, 0]
])

# STEP 4: Predict Clusters
predictions = model.predict(new_points)

print("BIRCH CLUSTER PREDICTION")
print("------------------------")

for i, point in enumerate(new_points):
    print(
        f"Point {point} belongs to Cluster {predictions[i]}"
    )

# STEP 5: Visualize Results
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=model.labels_,
    cmap="viridis",
    s=35,
    edgecolors="black",
    label="Training Data"
)

plt.scatter(
    new_points[:, 0],
    new_points[:, 1],
    c=predictions,
    cmap="viridis",
    marker="*",
    s=250,
    edgecolors="red",
    linewidths=1.5,
    label="New Data Points"
)

plt.title("BIRCH Cluster Prediction")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

print("\nBIRCH Cluster Prediction Completed Successfully!")
