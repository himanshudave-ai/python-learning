
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto"
)
X_tsne = tsne.fit_transform(X_scaled)

# Create comparison plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

colors = ["blue", "orange", "green"]

for i, name in enumerate(iris.target_names):
    axes[0].scatter(
        X_pca[y == i, 0],
        X_pca[y == i, 1],
        color=colors[i],
        label=name
    )

    axes[1].scatter(
        X_tsne[y == i, 0],
        X_tsne[y == i, 1],
        color=colors[i],
        label=name
    )

axes[0].set_title("PCA Visualization")
axes[1].set_title("t-SNE Visualization")

for ax in axes:
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.legend()
    ax.grid(True)

plt.suptitle("PCA vs t-SNE Comparison")
plt.tight_layout()
plt.show()

print("PCA Variance Retained:",
      round(sum(pca.explained_variance_ratio_) * 100, 2), "%")

print("Original Features:", X.shape[1])
print("Reduced Features:", X_tsne.shape[1])

print("PCA vs t-SNE Comparison Completed!")
