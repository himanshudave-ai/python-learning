
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Create DataFrame
df = pd.DataFrame(
    X,
    columns=iris.feature_names
)

# Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42,
    init="pca",
    learning_rate="auto"
)

X_reduced = tsne.fit_transform(X_scaled)

# Create Result DataFrame
results = pd.DataFrame({
    "Dimension 1": X_reduced[:, 0],
    "Dimension 2": X_reduced[:, 1],
    "Species": [iris.target_names[i] for i in y]
})

# Display Results
print("COMPLETE t-SNE PROJECT")
print("----------------------")
print(results.head())

print("\nOriginal Dimensions:", X.shape[1])
print("Reduced Dimensions:", X_reduced.shape[1])
print("KL Divergence:", round(tsne.kl_divergence_, 4))

# Visualize Results
plt.figure(figsize=(10, 7))

colors = ["blue", "orange", "green"]

for i, name in enumerate(iris.target_names):
    plt.scatter(
        X_reduced[y == i, 0],
        X_reduced[y == i, 1],
        color=colors[i],
        label=name
    )

plt.title("Complete t-SNE Project - Iris Dataset")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nt-SNE Project Completed Successfully!")
