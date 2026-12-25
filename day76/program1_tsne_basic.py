
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# STEP 1: Generate Sample Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    n_features=5,
    random_state=42
)

# STEP 2: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto"
)

X_tsne = tsne.fit_transform(X_scaled)

# STEP 4: Display Results
print("BASIC t-SNE RESULTS")
print("-------------------")

print("Original Data Shape:", X.shape)
print("Reduced Data Shape:", X_tsne.shape)

# STEP 5: Visualize Results
plt.figure(figsize=(9, 6))

plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=y,
    cmap="viridis",
    edgecolors="black"
)

plt.title("Basic t-SNE Visualization")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()

print("\nt-SNE Implementation Completed Successfully!")
