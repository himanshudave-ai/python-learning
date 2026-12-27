
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Sample Dataset
X, y = make_blobs(
    n_samples=200,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Train Gaussian Mixture Model
gmm = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42
)

gmm.fit(X)

# STEP 3: Predict Cluster Labels
labels = gmm.predict(X)

# STEP 4: Calculate Cluster Probabilities
probabilities = gmm.predict_proba(X)

# STEP 5: Display Probability of First 10 Points
print("GMM CLUSTER PROBABILITIES")
print("-------------------------")

for i in range(10):
    print(f"Data Point {i + 1}:")
    print("Cluster Probabilities:", np.round(probabilities[i], 3))
    print("Assigned Cluster:", labels[i])
    print()

# STEP 6: Visualize Clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50,
    edgecolors="black"
)

plt.title("GMM Cluster Probability - Cluster Assignment")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.show()

# STEP 7: Display Average Cluster Probabilities
print("AVERAGE CLUSTER PROBABILITIES")
print("-----------------------------")

print(np.round(probabilities.mean(axis=0), 3))

print("\nGMM Probability Analysis Completed Successfully!")
