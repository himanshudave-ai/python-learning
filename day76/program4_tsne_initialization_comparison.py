
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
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

# STEP 3: Define Initialization Methods
initializations = ["pca", "random"]

# STEP 4: Create Comparison Plots
plt.figure(figsize=(12, 5))

for i, method in enumerate(initializations):

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init=method,
        random_state=42
    )

    X_tsne = tsne.fit_transform(X_scaled)

    plt.subplot(1, 2, i + 1)

    plt.scatter(
        X_tsne[:, 0],
        X_tsne[:, 1],
        c=y,
        cmap="viridis",
        edgecolors="black"
    )

    plt.title(f"Initialization = {method}")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.grid(True)

plt.suptitle("Effect of Initialization on t-SNE", fontsize=15)
plt.tight_layout()
plt.show()

print("t-SNE Initialization Comparison Completed Successfully!")
