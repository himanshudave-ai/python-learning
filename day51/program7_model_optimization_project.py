
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = RandomForestClassifier(random_state=42)

# Define hyperparameters
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [2, 3, 4, 5, None],
    "min_samples_split": [2, 5]
}

# Define cross validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Perform Grid Search
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# Select best model
best_model = grid_search.best_estimator_

# Make predictions
predictions = best_model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("MODEL OPTIMIZATION PROJECT")
print("--------------------------")

print("Total Parameter Combinations:",
      len(grid_search.cv_results_["params"]))

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation Accuracy:",
      round(grid_search.best_score_ * 100, 2), "%")

print("\nTest Accuracy:",
      round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))

print("CONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nModel Optimization Completed!")
