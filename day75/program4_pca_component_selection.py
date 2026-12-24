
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

# STEP 2: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Test Different Component Counts
components = [1, 2, 3, 4, 5]
variance_scores = []

for n in components:
    pca = PCA(n_components=n)
    X_reduced = pca.fit_transform(X_scaled)

    variance = sum(pca.explained_variance_ratio_) * 100
    variance_scores.append(variance)

    print(f"{n} Components: {variance:.2f}% variance retained")

# STEP 4: Visualize Results
plt.figure(figsize=(9, 6))

plt.plot(
    components,
    variance_scores,
    marker="o",
    linewidth=2
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Total Explained Variance (%)")
plt.title("PCA Component Selection Analysis")

plt.xticks(components)
plt.ylim(0, 105)
plt.grid(True)

plt.tight_layout()
plt.show()

print("\nPCA Component Selection Completed Successfully!")
