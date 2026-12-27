
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Train GMM Model
gmm = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42,
    n_init=5
)

gmm.fit(X)

# STEP 3: Predict Clusters
labels = gmm.predict(X)

# STEP 4: Calculate Probabilities
probabilities = gmm.predict_proba(X)

# STEP 5: Evaluate Model
aic = gmm.aic(X)
bic = gmm.bic(X)

# STEP 6: Detect Anomalies
scores = gmm.score_samples(X)
threshold = np.percentile(scores, 2)

anomalies = scores < threshold

# STEP 7: Display Results
print("COMPLETE GMM CLUSTERING PROJECT")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))
print("AIC Score:", round(aic, 2))
print("BIC Score:", round(bic, 2))
print("Detected Anomalies:", np.sum(anomalies))

print("\nCLUSTER DISTRIBUTION")

for cluster in sorted(set(labels)):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} points")

print("\nPROBABILITY OF FIRST 5 DATA POINTS")

for i in range(5):
    print(
        f"Point {i + 1}:",
        np.round(probabilities[i], 3)
    )

# STEP 8: Visualize Results
plt.figure(figsize=(10, 7))

plt.scatter(
    X[~anomalies, 0],
    X[~anomalies, 1],
    c=labels[~anomalies],
    cmap="viridis",
    s=45,
    edgecolors="black",
    label="Normal Points"
)

plt.scatter(
    X[anomalies, 0],
    X[anomalies, 1],
    color="red",
    marker="X",
    s=100,
    label="Potential Anomalies"
)

plt.title("Complete Gaussian Mixture Model Project")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nGMM PROJECT COMPLETED SUCCESSFULLY!")
