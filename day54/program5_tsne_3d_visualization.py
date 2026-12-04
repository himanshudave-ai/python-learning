
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply t-SNE
tsne = TSNE(
    n_components=3,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto"
)

X_tsne = tsne.fit_transform(X_scaled)

# Create 3D visualization
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

colors = ["blue", "orange", "green"]

for i, name in enumerate(iris.target_names):
    ax.scatter(
        X_tsne[y == i, 0],
        X_tsne[y == i, 1],
        X_tsne[y == i, 2],
        color=colors[i],
        label=name
    )

ax.set_title("t-SNE 3D Visualization of Iris Dataset")
ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.set_zlabel("t-SNE Dimension 3")
ax.legend()

plt.show()

print("Original Dimensions:", X.shape[1])
print("Reduced Dimensions:", X_tsne.shape[1])
print("3D t-SNE Visualization Completed!")
