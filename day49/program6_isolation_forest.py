
import numpy as np
from sklearn.ensemble import IsolationForest

# Create sample dataset
X = np.array([
    [10, 12],
    [11, 13],
    [10, 11],
    [12, 14],
    [11, 12],
    [10, 13],
    [12, 12],
    [11, 11],
    [10, 14],
    [12, 13],
    [100, 120],
    [110, 130]
])

# Create Isolation Forest model
model = IsolationForest(
    contamination=0.15,
    random_state=42
)

# Train model and predict anomalies
predictions = model.fit_predict(X)

# Display results
print("ISOLATION FOREST ANOMALY DETECTION")
print("----------------------------------")

for i, prediction in enumerate(predictions):
    if prediction == 1:
        print("Sample", i + 1, ":", X[i], "- Normal")
    else:
        print("Sample", i + 1, ":", X[i], "- Anomaly")

# Count normal and abnormal samples
normal_count = np.sum(predictions == 1)
anomaly_count = np.sum(predictions == -1)

print("\nNormal Samples:", normal_count)
print("Anomaly Samples:", anomaly_count)
