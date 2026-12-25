
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from mpl_toolkits.mplot3d import Axes3D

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

# STEP 3: Apply 2D t-SNE
tsne_2d = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto"
)

X_2d = tsne_2d.fit_transform(X_scaled)

# STEP 4: Apply 3D t-SNE
tsne_3d = TSNE(
    n_components=3,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto"
)

X_3d = tsne_3d.fit_transform(X_scaled)

# STEP 5: Display 2D and 3D Results
fig = plt.figure(figsize=(14, 6))

# 2D Visualization
ax1 = fig.add_subplot(1, 2, 1)

scatter1 = ax1.scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=y,
    cmap="viridis",
    edgecolors="black"
)

ax1.set_title("2D t-SNE Visualization")
ax1.set_xlabel("Component 1")
ax1.set_ylabel("Component 2")
ax1.grid(True)

# 3D Visualization
ax2 = fig.add_subplot(1, 2, 2, projection="3d")

ax2.scatter(
    X_3d[:, 0],
    X_3d[:, 1],
    X_3d[:, 2],
    c=y,
    cmap="viridis",
    edgecolors="black"
)

ax2.set_title("3D t-SNE Visualization")
ax2.set_xlabel("Component 1")
ax2.set_ylabel("Component 2")
ax2.set_zlabel("Component 3")

plt.suptitle("Comparison of 2D and 3D t-SNE", fontsize=15)
plt.tight_layout()
plt.show()

print("Original Data Shape:", X.shape)
print("2D Reduced Shape:", X_2d.shape)
print("3D Reduced Shape:", X_3d.shape)

print("\nt-SNE Dimension Comparison Completed Successfully!")
