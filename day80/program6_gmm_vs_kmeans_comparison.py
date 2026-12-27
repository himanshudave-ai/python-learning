
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=[1.0, 1.5, 0.7, 1.2],
    random_state=42
)

# STEP 2: Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# STEP 3: Apply Gaussian Mixture Model
gmm = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42
)

gmm_labels = gmm.fit_predict(X)

# STEP 4: Compare Results
print("K-MEANS VS GMM COMPARISON")
print("-------------------------")

print("Total Data Points:", len(X))
print("K-Means Clusters:", len(set(kmeans_labels)))
print("GMM Clusters:", len(set(gmm_labels)))

print("K-Means Inertia:", round(kmeans.inertia_, 2))
print("GMM AIC:", round(gmm.aic(X), 2))
print("GMM BIC:", round(gmm.bic(X), 2))

# STEP 5: Visualize Both Models
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=40
)

axes[0].set_title("K-Means Clustering")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=gmm_labels,
    cmap="viridis",
    s=40
)

axes[1].set_title("Gaussian Mixture Model")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("K-Means vs GMM Clustering")
plt.tight_layout()
plt.show()

print("\nModel Comparison Completed Successfully!")
