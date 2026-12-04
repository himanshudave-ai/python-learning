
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
    learning_rate="auto",
    init="pca",
    random_state=42
)

X_tsne = tsne.fit_transform(X_scaled)

# Display KL Divergence
print("t-SNE KL DIVERGENCE")
print("-------------------")

print("KL Divergence:", round(tsne.kl_divergence_, 4))

print("\nOPTIMIZATION DETAILS")
print("-------------------")

print("Iterations:", tsne.n_iter_)
print("Perplexity:", tsne.perplexity)
print("Learning Rate:", tsne.learning_rate)

print("\nt-SNE KL Divergence Analysis Completed!")
