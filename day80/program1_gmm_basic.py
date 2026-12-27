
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

# STEP 2: Create GMM Model
model = GaussianMixture(
    n_components=4,
    random_state=42
)

# STEP 3: Train Model
model.fit(X)

# STEP 4: Predict Clusters
labels = model.predict(X)

# STEP 5: Calculate Cluster Probabilities
probabilities = model.predict_proba(X)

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

plt.title("Basic Gaussian Mixture Model Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 7: Display Results
print("GAUSSIAN MIXTURE MODEL RESULTS")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))
print("Converged:", model.converged_)
print("Number of Iterations:", model.n_iter_)
print("Log Likelihood:", round(model.score(X), 4))

print("\nCluster Distribution:")

for cluster in sorted(set(labels)):
    count = sum(labels == cluster)
    print(f"Cluster {cluster}: {count} points")

print("\nSample Cluster Probabilities:")
print(probabilities[:5].round(3))

print("\nGMM Clustering Completed Successfully!")
