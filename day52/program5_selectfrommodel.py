
from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model and select important features
selector = SelectFromModel(
    estimator=model,
    threshold="mean"
)

selector.fit(X, y)

# Display feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": selector.estimator_.feature_importances_,
    "Selected": selector.get_support()
})

print("SELECT FROM MODEL")
print("-----------------")

print(importance.sort_values(
    by="Importance",
    ascending=False
))

# Transform dataset
X_selected = selector.transform(X)

print("\nSELECTED FEATURES:")

for feature in X.columns[selector.get_support()]:
    print(feature)

print("\nOriginal Features:", X.shape[1])
print("Selected Features:", X_selected.shape[1])

print("\nFeature Selection Completed!")
