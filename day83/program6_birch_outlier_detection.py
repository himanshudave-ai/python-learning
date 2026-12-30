
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score

# STEP 1: Generate Normal Data
X_normal, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=0.7,
    random_state=42
)

# STEP 2: Generate Artificial Outliers
rng = np.random.default_rng(42)

X_outliers = rng.uniform(
    low=-12,
    high=12,
    size=(30, 2)
)

# STEP 3: Combine Dataset
X = np.vstack([X_normal, X_outliers])

true_labels = np.concatenate([
    np.zeros(len(X_normal)),
    np.ones(len(X_outliers))
])

# STEP 4: Train BIRCH on Normal Data Only
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

model.fit(X_normal)

# STEP 5: Calculate Distance from Nearest CF Center
cf_centers = model.subcluster_centers_

distances = np.linalg.norm(
    X[:, np.newaxis, :] - cf_centers[np.newaxis, :, :],
    axis=2
)

nearest_distances = np.min(distances, axis=1)

# STEP 6: Define Outlier Threshold
threshold = np.percentile(
    nearest_distances[:len(X_normal)],
    99
)

predicted_labels = (
    nearest_distances > threshold
).astype(int)

# STEP 7: Evaluate Detection
print("BIRCH OUTLIER DETECTION RESULTS")
print("--------------------------------")

print("Normal Data Points:", len(X_normal))
print("Artificial Outliers:", len(X_outliers))
print("Detection Threshold:", round(threshold, 4))

print(
    "Detected Outliers:",
    int(np.sum(predicted_labels))
)

print(
    "Actual Outliers:",
    int(np.sum(true_labels))
)

print("\nCONFUSION MATRIX")
print(confusion_matrix(true_labels, predicted_labels))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=["Normal", "Outlier"],
        zero_division=0
    )
)

print(
    "Precision:",
    round(precision_score(true_labels, predicted_labels), 4)
)

print(
    "Recall:",
    round(recall_score(true_labels, predicted_labels), 4)
)

# STEP 8: Visualize Results
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(
    X_normal[:, 0],
    X_normal[:, 1],
    c="blue",
    s=25,
    label="Normal Data"
)

axes[0].scatter(
    X_outliers[:, 0],
    X_outliers[:, 1],
    c="red",
    marker="x",
    s=55,
    label="Artificial Outliers"
)

axes[0].set_title("Original Dataset")
axes[0].legend()
axes[0].grid(True)

normal_mask = predicted_labels == 0
outlier_mask = predicted_labels == 1

axes[1].scatter(
    X[normal_mask, 0],
    X[normal_mask, 1],
    c="blue",
    s=25,
    label="Predicted Normal"
)

axes[1].scatter(
    X[outlier_mask, 0],
    X[outlier_mask, 1],
    c="red",
    marker="x",
    s=55,
    label="Predicted Outlier"
)

axes[1].set_title("BIRCH Outlier Detection")
axes[1].legend()
axes[1].grid(True)

plt.suptitle("BIRCH Distance-Based Outlier Detection")
plt.tight_layout()
plt.show()

print("\nBIRCH Outlier Detection Completed Successfully!")
