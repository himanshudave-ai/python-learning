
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

# STEP 3: Define Perplexity Values
perplexity_values = [5, 15, 30, 50]

# STEP 4: Create Comparison Plots
plt.figure(figsize=(14, 10))

for i, perplexity in enumerate(perplexity_values):

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
        init="pca",
        learning_rate="auto"
    )

    X_tsne = tsne.fit_transform(X_scaled)

    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X_tsne[:, 0],
        X_tsne[:, 1],
        c=y,
        cmap="viridis",
        edgecolors="black"
    )

    plt.title(f"Perplexity = {perplexity}")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.grid(True)

plt.suptitle("Effect of Perplexity on t-SNE", fontsize=16)
plt.tight_layout()
plt.show()

print("t-SNE Perplexity Comparison Completed Successfully!")
