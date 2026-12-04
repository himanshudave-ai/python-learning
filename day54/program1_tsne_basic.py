
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42
)

X_tsne = tsne.fit_transform(X_scaled)

# Convert result into DataFrame
tsne_df = pd.DataFrame(
    X_tsne,
    columns=["Dimension 1", "Dimension 2"]
)

print("ORIGINAL DATASET")
print(X.head())

print("\nDATA AFTER t-SNE")
print(tsne_df.head())

print("\nOriginal Features:", X.shape[1])
print("Reduced Dimensions:", X_tsne.shape[1])

print("\nt-SNE Completed Successfully!")
