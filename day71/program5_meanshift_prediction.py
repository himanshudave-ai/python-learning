
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift

# STEP 1: Generate Training Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Train Mean Shift Model
model = MeanShift(bandwidth=2.0)
model.fit(X)

labels = model.labels_
centers = model.cluster_centers_

# STEP 3: Create New Data Points
new_points = np.array([
    [-8.5, 7.0],
    [-2.5, 9.0],
    [4.8, 2.0],
    [-7.0, -7.0],
    [0.0, 0.0]
])

# STEP 4: Predict Clusters
predictions = model.predict(new_points)

# STEP 5: Display Predictions
print("MEAN SHIFT NEW DATA PREDICTIONS")
print("--------------------------------")

for point, cluster in zip(new_points, predictions):
    print(f"Point {point} --> Cluster {cluster}")

# STEP 6: Visualize Results
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40,
    edgecolors="black",
    label="Training Data"
)

plt.scatter(
    new_points[:, 0],
    new_points[:, 1],
    c="red",
    marker="*",
    s=300,
    edgecolors="black",
    label="New Data Points"
)

plt.title("Mean Shift - New Data Prediction")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nMean Shift Prediction Completed Successfully!")
