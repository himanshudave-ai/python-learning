
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    random_state=42
)

X_tsne = tsne.fit_transform(X_scaled)

# Display reduced shape
print("t-SNE DIMENSIONALITY REDUCTION")
print("--------------------------------")
print("Original Shape:", X.shape)
print("Reduced Shape:", X_tsne.shape)

# Visualize results
plt.figure(figsize=(9, 6))

for i, name in enumerate(iris.target_names):
    plt.scatter(
        X_tsne[y == i, 0],
        X_tsne[y == i, 1],
        label=name
    )

plt.title("t-SNE Visualization - Iris Dataset")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")
plt.legend()
plt.grid(True)

plt.show()
