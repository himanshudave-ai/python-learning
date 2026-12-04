
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Different perplexity values
perplexities = [5, 30, 50]

plt.figure(figsize=(15, 4))

for i, perplexity in enumerate(perplexities):

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=42
    )

    X_tsne = tsne.fit_transform(X_scaled)

    plt.subplot(1, 3, i + 1)

    for j, name in enumerate(iris.target_names):
        plt.scatter(
            X_tsne[y == j, 0],
            X_tsne[y == j, 1],
            label=name,
            s=25
        )

    plt.title(f"Perplexity = {perplexity}")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()

plt.tight_layout()
plt.show()

print("Perplexity Comparison Completed!")
