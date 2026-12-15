
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Get Outlier Scores
outlier_scores = model.outlier_scores_

# STEP 4: Calculate Outlier Threshold
threshold = np.percentile(outlier_scores, 95)

outliers = outlier_scores >= threshold

# STEP 5: Display Results
print("HDBSCAN OUTLIER DETECTION")
print("-------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels) - {-1}))
print("Potential Outliers:", np.sum(outliers))
print("Outlier Threshold:", round(threshold, 3))
print("Maximum Outlier Score:",
      round(np.max(outlier_scores), 3))

# STEP 6: Visualize Outliers
plt.figure(figsize=(10, 7))

plt.scatter(
    X[~outliers, 0],
    X[~outliers, 1],
    color="blue",
    label="Normal Points"
)

plt.scatter(
    X[outliers, 0],
    X[outliers, 1],
    color="red",
    marker="x",
    s=80,
    label="Potential Outliers"
)

plt.title("HDBSCAN Outlier Detection")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

# STEP 7: Outlier Score Distribution
plt.figure(figsize=(9, 5))

plt.hist(
    outlier_scores,
    bins=30,
    edgecolor="black"
)

plt.axvline(
    threshold,
    color="red",
    linestyle="--",
    label="95th Percentile Threshold"
)

plt.title("HDBSCAN Outlier Score Distribution")
plt.xlabel("Outlier Score")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True)

plt.show()

print("HDBSCAN Outlier Detection Completed!")
