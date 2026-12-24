
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# STEP 1: Generate Dataset
X, y = make_classification(
    n_samples=300,
    n_features=5,
    n_informative=4,
    n_redundant=1,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# STEP 4: Explained Variance
explained_variance = pca.explained_variance_ratio_

cumulative_variance = explained_variance.cumsum()

print("PCA EXPLAINED VARIANCE ANALYSIS")
print("--------------------------------")

for i, variance in enumerate(explained_variance):
    print(f"PC{i + 1}: {variance * 100:.2f}%")

print("\nCumulative Explained Variance:")
for i, variance in enumerate(cumulative_variance):
    print(f"First {i + 1} Components: {variance * 100:.2f}%")

# STEP 5: Visualize Results
plt.figure(figsize=(10, 6))

plt.bar(
    range(1, len(explained_variance) + 1),
    explained_variance * 100,
    label="Individual Variance"
)

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance * 100,
    marker="o",
    color="red",
    label="Cumulative Variance"
)

plt.xlabel("Principal Components")
plt.ylabel("Explained Variance (%)")
plt.title("PCA Explained Variance Analysis")

plt.xticks(range(1, len(explained_variance) + 1))
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("\nPCA Variance Analysis Completed Successfully!")
