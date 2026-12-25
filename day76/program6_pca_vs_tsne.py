
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    n_features=5,
    random_state=42
)

# STEP 2: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# STEP 4: Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto"
)

X_tsne = tsne.fit_transform(X_scaled)

# STEP 5: Create Comparison Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# PCA Visualization
axes[0].scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="viridis",
    edgecolors="black"
)

axes[0].set_title("PCA Visualization")
axes[0].set_xlabel("Principal Component 1")
axes[0].set_ylabel("Principal Component 2")
axes[0].grid(True)

# t-SNE Visualization
axes[1].scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=y,
    cmap="viridis",
    edgecolors="black"
)

axes[1].set_title("t-SNE Visualization")
axes[1].set_xlabel("t-SNE Component 1")
axes[1].set_ylabel("t-SNE Component 2")
axes[1].grid(True)

plt.suptitle("PCA vs t-SNE Comparison", fontsize=16)
plt.tight_layout()
plt.show()

# STEP 6: Display Results
print("PCA vs t-SNE RESULTS")
print("--------------------")
print("Original Shape:", X.shape)
print("PCA Reduced Shape:", X_pca.shape)
print("t-SNE Reduced Shape:", X_tsne.shape)

print("\nPCA Explained Variance:")
print(pca.explained_variance_ratio_)

print("\nPCA vs t-SNE Comparison Completed Successfully!")
