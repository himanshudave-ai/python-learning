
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

# Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    random_state=42
)

X_tsne = tsne.fit_transform(X_scaled)

# Create visualization
plt.figure(figsize=(10, 7))

for i, name in enumerate(iris.target_names):
    plt.scatter(
        X_tsne[y == i, 0],
        X_tsne[y == i, 1],
        label=name,
        s=50
    )

plt.title("t-SNE 2D Visualization of Iris Dataset")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.legend()
plt.grid(True)

plt.show()

print("t-SNE Visualization Completed!")
