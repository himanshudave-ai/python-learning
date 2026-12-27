
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Test Different Numbers of Components
n_components = range(1, 9)

aic_scores = []
bic_scores = []

for k in n_components:
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        random_state=42,
        n_init=5
    )

    gmm.fit(X)

    aic_scores.append(gmm.aic(X))
    bic_scores.append(gmm.bic(X))

# STEP 3: Find Best Model
best_aic = n_components[np.argmin(aic_scores)]
best_bic = n_components[np.argmin(bic_scores)]

print("GMM MODEL SELECTION RESULTS")
print("---------------------------")

for k, aic, bic in zip(n_components, aic_scores, bic_scores):
    print(f"Components: {k}, AIC: {aic:.2f}, BIC: {bic:.2f}")

print("\nBest Number of Components")
print("Based on AIC:", best_aic)
print("Based on BIC:", best_bic)

# STEP 4: Plot AIC and BIC
plt.figure(figsize=(9, 6))

plt.plot(n_components, aic_scores, marker="o", label="AIC")
plt.plot(n_components, bic_scores, marker="s", label="BIC")

plt.xlabel("Number of Components")
plt.ylabel("Score")
plt.title("GMM Model Selection using AIC and BIC")
plt.xticks(list(n_components))
plt.legend()
plt.grid(True)

plt.show()

print("\nGMM Model Selection Completed Successfully!")
